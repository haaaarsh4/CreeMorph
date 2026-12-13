"""Validate the released morphological knowledge graph."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
GRAPH = ROOT / "data/ontology/knowledge_graph.jsonld"
SHAPES = ROOT / "ontology/shapes.ttl"
SUMMARY = ROOT / "data/ontology/summary.json"
SITE = ROOT / "website/assets/data/ontology.json"

ALLOWED_STATUS = {
    "crm:statusObserved", "crm:statusAnalyserDerived", "crm:statusHumanAttested",
    "crm:statusInduced", "crm:statusExperimentDerived", "crm:statusUnverified",
    "crm:statusContested", "crm:statusRejected",
}


def as_list(v: Any) -> list[Any]:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def types(n: dict[str, Any]) -> list[str]:
    t = n.get("@type", [])
    return [t] if isinstance(t, str) else list(t)


def one(v: Any) -> Any:
    if isinstance(v, list):
        return v[0] if v else None
    return v


def ref_id(v: Any) -> str | None:
    if isinstance(v, list):
        return ref_id(v[0]) if v else None
    if isinstance(v, dict):
        return v.get("@id")
    return v if isinstance(v, str) and v.startswith("http") else None


def literal(v: Any) -> str | None:
    if isinstance(v, list):
        return literal(v[0]) if v else None
    if isinstance(v, dict):
        if "@value" in v:
            return str(v["@value"])
        return None
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    return None


def load_graph(path: Path = GRAPH) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = payload.get("@graph")
    if not isinstance(graph, list):
        raise ValueError("JSON-LD has no @graph array")
    nodes: dict[str, dict[str, Any]] = {}
    for n in graph:
        nid = n.get("@id")
        if not nid:
            raise ValueError("node without @id")
        if nid in nodes:
            raise ValueError(f"duplicate @id: {nid}")
        nodes[nid] = n
    return nodes, payload


def validate_nodes(nodes: dict[str, dict[str, Any]], summary: dict[str, Any] | None = None) -> list[str]:
    errors: list[str] = []
    by_type: dict[str, list[dict[str, Any]]] = {}
    for n in nodes.values():
        for t in types(n):
            by_type.setdefault(t, []).append(n)

    for nid, n in nodes.items():
        for prop, v in n.items():
            if not prop.startswith("crm:"):
                continue
            for item in as_list(v):
                rid = ref_id(item)
                if rid and rid.startswith("https://") and rid not in nodes:
                    errors.append(f"dangling {nid} {prop} -> {rid}")

    # Words.
    for n in by_type.get("crm:WordForm", []):
        nid = n["@id"]
        if len(as_list(n.get("crm:hasSurfaceString"))) != 1:
            errors.append(f"{nid}: WordForm needs exactly one hasSurfaceString")
        if len(as_list(n.get("crm:hasDialect"))) != 1:
            errors.append(f"{nid}: WordForm needs exactly one dialect")
        if not as_list(n.get("crm:inDataset")):
            errors.append(f"{nid}: WordForm needs a dataset")
        if not as_list(n.get("crm:hasEvidence")):
            errors.append(f"{nid}: WordForm needs evidence")
        if not as_list(n.get("crm:hasSegmentation")):
            errors.append(f"{nid}: WordForm needs a segmentation")
        for s in as_list(n.get("crm:hasSegmentation")):
            if ref_id(s) not in nodes:
                errors.append(f"{nid}: segmentation reference missing")

    # Segmentations and components.
    for n in by_type.get("crm:Segmentation", []):
        nid = n["@id"]
        if len(as_list(n.get("crm:segments"))) != 1:
            errors.append(f"{nid}: Segmentation needs one segments")
        if not as_list(n.get("crm:containsComponent")):
            errors.append(f"{nid}: Segmentation has no components")
        if len(as_list(n.get("crm:hasMethod"))) != 1:
            errors.append(f"{nid}: Segmentation needs one method")
        if len(as_list(n.get("crm:usedDataset"))) != 1:
            errors.append(f"{nid}: Segmentation needs one dataset")
        if not as_list(n.get("crm:hasEvidence")):
            errors.append(f"{nid}: Segmentation has no evidence")
        comps = [nodes[ref_id(c)] for c in as_list(n.get("crm:containsComponent"))
                 if ref_id(c) in nodes]
        comps.sort(key=lambda c: one(c.get("crm:componentIndex")) or 0)
        expected_index, expected_offset, text = 0, 0, ""
        for c in comps:
            idx = one(c.get("crm:componentIndex"))
            start = one(c.get("crm:startOffset"))
            end = one(c.get("crm:endOffset"))
            if idx != expected_index:
                errors.append(f"{nid}: component index {idx} != {expected_index}")
            if start != expected_offset:
                errors.append(f"{nid}: component start {start} != {expected_offset}")
            if end is None or start is None or end < start:
                errors.append(f"{nid}: invalid offsets {start}-{end}")
                continue
            ss = nodes.get(ref_id(c.get("crm:hasSurfaceString")), {})
            part = literal(ss.get("crm:writtenRep")) or ""
            text += part
            expected_index += 1
            expected_offset = end
        wn = nodes.get(ref_id(n.get("crm:segments")), {})
        ss = nodes.get(ref_id(wn.get("crm:hasSurfaceString")), {})
        word = literal(ss.get("crm:writtenRep"))
        if word is None:
            errors.append(f"{nid}: cannot resolve word surface")
        elif text != word:
            errors.append(f"{nid}: components {text!r} do not join word {word!r}")

    for n in by_type.get("crm:SegmentationComponent", []):
        nid = n["@id"]
        for prop in ("crm:hasSurfaceString", "crm:componentIndex", "crm:startOffset",
                     "crm:endOffset", "crm:componentOf", "crm:componentSurface",
                     "crm:surfacePosition"):
            if not as_list(n.get(prop)):
                errors.append(f"{nid}: component missing {prop}")

    # Evidence.
    for n in by_type.get("crm:EvidenceRecord", []):
        nid = n["@id"]
        status = one(n.get("crm:evidenceStatus"))
        sid = ref_id(status)
        if sid not in ALLOWED_STATUS:
            errors.append(f"{nid}: unknown evidence status {sid}")
        for prop in ("crm:producedBy", "crm:usedDataset"):
            if len(as_list(n.get(prop))) != 1:
                errors.append(f"{nid}: evidence needs exactly one {prop}")
        if not as_list(n.get("crm:derivedFrom")):
            errors.append(f"{nid}: evidence has no derivedFrom")

    # Human key rows.
    for n in by_type.get("crm:HumanKeyRow", []):
        nid = n["@id"]
        for prop in ("crm:hasAuditStatus", "crm:hasSourceDocument", "crm:hasDialect",
                     "crm:splitType", "crm:lineage"):
            if not as_list(n.get(prop)):
                errors.append(f"{nid}: human row missing {prop}")
        if not as_list(n.get("crm:rowId")):
            errors.append(f"{nid}: human row missing rowId")

    # Candidates and validated morphemes.
    for n in by_type.get("crm:CandidateMorpheme", []):
        nid = n["@id"]
        for prop in ("crm:hasSurfaceString", "crm:candidateStatus", "crm:candidateBasis",
                     "crm:basedOnSurface"):
            if not as_list(n.get(prop)):
                errors.append(f"{nid}: candidate missing {prop}")
        if "crm:ValidatedMorpheme" in types(n):
            errors.append(f"{nid}: candidate typed as validated")
        if as_list(n.get("crm:hasMorphologicalRole")):
            errors.append(f"{nid}: candidate has an unsupported morphological role")
    for n in by_type.get("crm:ValidatedMorpheme", []):
        if not as_list(n.get("crm:validatedBy")):
            errors.append(f"{n['@id']}: validated morpheme has no validation record")

    # Surfaces.
    for n in by_type.get("crm:MorphemeSurface", []):
        nid = n["@id"]
        if len(as_list(n.get("crm:hasSurfaceString"))) != 1:
            errors.append(f"{nid}: surface needs one surface string")
        for prop in ("crm:surfaceFrequency", "crm:typeFrequency"):
            if not as_list(n.get(prop)):
                errors.append(f"{nid}: surface missing {prop}")

    # Source and status vocabulary are present.
    source_ids = {literal(n.get("crm:sourceId")) for n in by_type.get("crm:SourceDocument", [])}
    for source in ("OKIMASIS_TEXT", "DACANAY2024", "MEETCREE1981", "OXFORD2019",
                   "HARRIGAN2017", "ARPPE2019", "SCHMIRLER2020", "SNOEK2014",
                   "OKIMASIS_WORKBOOK", "BLOOMFIELD1934", "WOLVENGREY"):
        if source not in source_ids:
            errors.append(f"missing source document {source}")

    # Expected counts and composition.
    if summary:
        c = summary["counts"]
        checks = [
            ("benchmark_words", 1578),
            ("benchmark_rows", 1578),
            ("human_key_rows", 903),
            ("human_key_plains_rows", 469),
            ("human_key_woods_rows", 432),
            ("human_key_swampy_rows", 2),
            ("gold_train_types", 23568),
            ("inventory_surfaces", 7559),
            ("validated_morphemes", 0),
        ]
        for key, expected in checks:
            if c.get(key) != expected:
                errors.append(f"count {key}={c.get(key)} != {expected}")
        expected_buckets = {"monomorphemic": 395, "both_known": 731,
                            "suffix_only": 437, "stem_only": 15, "neither": 0}
        if summary.get("composition") != expected_buckets:
            errors.append(f"composition={summary.get('composition')} != {expected_buckets}")
        if summary.get("composition_expected") != expected_buckets:
            errors.append("published composition expected counts changed")
        if c.get("human_key_plains_words") != 462:
            # v2 keeps seven duplicate-word conflict rows; v1's 463 refers to a
            # different row set, so this is recorded rather than overwritten.
            errors.append("human-key v2 Plains word count changed; update the note deliberately")

    return errors


def validate_site(nodes: dict[str, dict[str, Any]], site_path: Path = SITE) -> list[str]:
    errors: list[str] = []
    payload = json.loads(site_path.read_text(encoding="utf-8"))
    site_ids = {n["id"] for n in payload.get("nodes", [])}
    if not site_ids:
        return ["site payload has no nodes"]
    for e in payload.get("edges", []):
        if e.get("source") not in site_ids or e.get("target") not in site_ids:
            errors.append(f"site edge dangling: {e}")
    for n in payload["nodes"]:
        if n.get("kind") == "word":
            if not n.get("segments"):
                errors.append(f"site word has no segments: {n['id']}")
            for seg in n["segments"]:
                if seg.get("method") == "unknown":
                    errors.append(f"site word has unknown method: {n['id']}")
        if n.get("kind") == "candidate" and n.get("status") != "unvalidated":
            errors.append(f"site candidate status changed: {n['id']}")
    meta = payload.get("meta", {})
    if meta.get("counts", {}).get("validated_morphemes") != 0:
        errors.append("site payload claims a validated morpheme")
    return errors


def shacl_check() -> tuple[bool, str]:
    try:
        import rdflib  # type: ignore
        from pyshacl import validate  # type: ignore
    except Exception as exc:  # pragma: no cover - optional dependency
        return False, f"pyshacl/rdflib not installed ({exc.__class__.__name__}); SHACL run skipped"
    data = rdflib.Graph().parse(GRAPH.as_posix(), format="json-ld")
    shapes = rdflib.Graph().parse(SHAPES.as_posix(), format="turtle")
    conforms, _, report = validate(data, shacl_graph=shapes, inference="rdfs",
                                   abort_on_first=False, allow_infos=False)
    return bool(conforms), str(report)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shacl", action="store_true", help="also run pyshacl if installed")
    args = ap.parse_args(list(argv) if argv is not None else None)

    summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else None
    nodes, _ = load_graph()
    errors = validate_nodes(nodes, summary)
    errors += validate_site(nodes)

    if args.shacl:
        ok, report = shacl_check()
        print("SHACL:", "conforms" if ok else "not run/failed")
        if not ok:
            # A missing optional dependency is a limitation, not a graph failure.
            if "not installed" in report:
                print(report)
            else:
                errors.append("SHACL: " + report[:4000])

    if errors:
        for e in errors[:50]:
            print("ERROR:", e, file=sys.stderr)
        print(f"{len(errors)} validation errors", file=sys.stderr)
        return 1
    print(f"validated {len(nodes)} nodes; composition and evidence invariants hold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
