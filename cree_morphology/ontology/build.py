"""Build the evidence-backed Plains Cree morphological knowledge graph."""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
ONTO = "https://haaaarsh4.github.io/cree-morphology-research/ontology#"
KGD = "https://haaaarsh4.github.io/cree-morphology-research/kg/"
VERSION = "1.0.0"
BUILT = date.today().isoformat()

GOLD_BENCH = ROOT / "data/gold/gold_heldout_benchmark.jsonl"
GOLD_TRAIN = ROOT / "data/gold/gold_train_types.jsonl.gz"
KEY_V2 = ROOT / "data/human_key/cree_splits_v2.csv"
TRAIN_COUNTS = ROOT / "results/train_morph_counts.json"
MORPH_VOCAB = ROOT / "results/morph_vocab.json"
ALLOMORPH = ROOT / "results/allomorph_clusters.json"
FIGURES = ROOT / "website/assets/data/figures.json"
GOLD_STATS = ROOT / "data/gold/gold_stats.json"
HUMAN_STATS = ROOT / "results/human_key_stats.json"
OUT_JSONLD = ROOT / "data/ontology/knowledge_graph.jsonld"
OUT_SUMMARY = ROOT / "data/ontology/summary.json"
OUT_SITE = ROOT / "website/assets/data/ontology.json"
OUT_REVIEW = ROOT / "data/ontology/review_queue.json"


def sha(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def iri(kind: str, key: str) -> str:
    return f"{KGD}{kind}/{sha(kind, key)}"


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def local_name(uri: str) -> str:
    return uri.rsplit("#", 1)[-1]


class Graph:
    """Small deterministic JSON-LD graph writer with duplicate removal."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}

    def node(self, node_id: str, types: str | list[str], label: str | None = None,
             label_lang: str = "en", **props: Any) -> dict[str, Any]:
        n = self.nodes.setdefault(node_id, {"@id": node_id})
        existing = n.get("@type", [])
        if isinstance(existing, str):
            existing = [existing]
        for t in ([types] if isinstance(types, str) else types):
            if t not in existing:
                existing.append(t)
        n["@type"] = existing if len(existing) > 1 else existing[0]
        if label:
            n["rdfs:label"] = {"@value": label, "@language": label_lang}
        for key, value in props.items():
            if value is not None:
                # Accept compact IRIs for vocabularies other than crm; plain
                # keys are project terms and get the crm: prefix.
                prop = key if ":" in key else "crm:" + key
                self.add(node_id, prop, value)
        return n

    def add(self, node_id: str, prop: str, value: Any) -> None:
        n = self.nodes[node_id]
        vals = n.get(prop)
        if vals is None:
            n[prop] = value
            return
        if not isinstance(vals, list):
            vals = [vals]
            n[prop] = vals
        if isinstance(value, list):
            for v in value:
                if v not in vals:
                    vals.append(v)
        elif value not in vals:
            vals.append(value)

    def ref(self, node_id: str) -> dict[str, str]:
        return {"@id": node_id}

    def text(self, value: str, lang: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"@value": value}
        if lang:
            out["@language"] = lang
        return out

    def serialize(self) -> dict[str, Any]:
        ctx = json.loads((ROOT / "ontology/context.jsonld").read_text(encoding="utf-8"))["@context"]
        return {"@context": ctx, "@graph": [self.nodes[k] for k in sorted(self.nodes)]}


# Source and method registry

SOURCES: dict[str, dict[str, str]] = {
    "OKIMASIS_TEXT": {
        "label": "Okimāsis, Cree: Language of the Plains (textbook)",
        "url": "https://ctl.uregina.ca/assets/creelanguageoftheplainstextbook.pdf",
        "licence": "CC BY-NC-ND 4.0 (stated on the workbook copyright page)",
        "note": "324 key rows; printed paradigms, examples and preverb hyphenation.",
    },
    "OKIMASIS_WORKBOOK": {
        "label": "Okimāsis, Cree: Language of the Plains (workbook)",
        "url": "https://ctl.uregina.ca/assets/creelanguageoftheplainsworkbook.pdf",
        "licence": "CC BY-NC-ND 4.0",
        "note": "22 key rows; drill sentences with hyphenated preverbs.",
    },
    "SCHMIRLER2020": {
        "label": "Schmirler, Harrigan, Arppe & Wolvengrey 2020, Plains Cree Verbal Derivational Morphology",
        "url": "https://altlab.ualberta.ca/wp-content/uploads/2020/01/PAC48_Schmirler_et_al.pdf",
        "licence": "© the authors; PDF publicly posted, no open licence stated",
        "note": "15 key rows.",
    },
    "SNOEK2014": {
        "label": "Snoek et al. 2014, Modeling the Noun Morphology of Plains Cree",
        "url": "https://aclanthology.org/W14-2205.pdf",
        "licence": "ACL Anthology, freely readable; no open licence stated",
        "note": "1 key row.",
    },
    "HARRIGAN2017": {
        "label": "Harrigan, Schmirler, Arppe et al. 2017, Learning from the computational modelling of the Plains Cree verb",
        "url": "https://doi.org/10.1007/s11525-017-9315-x",
        "licence": "© Springer; subscription article",
        "note": "67 key rows.",
    },
    "ARPPE2019": {
        "label": "Arppe, Schmirler, Harrigan & Wolvengrey 2019, A Morphosyntactically Tagged Corpus for Plains Cree",
        "url": "https://altlab.ualberta.ca/wp-content/uploads/2019/05/Arppe_et_al_PAC49.pdf",
        "licence": "© the authors; PDF publicly posted, no open licence stated",
        "note": "9 key rows; the paper's gold standard is FST-derived.",
    },
    "DACANAY2024": {
        "label": "Dacanay 2024, Woods Cree (nîhithawîwin): A Grammatical Description and Computational Modelling",
        "url": "https://era.library.ualberta.ca/items/6dfa8f9c-5ccb-4c4f-a84c-4719a11bb949",
        "licence": "© Daniel Benedict Dacanay 2024; ERA open-access repository",
        "note": "432 Woods Cree rows, kept separate from Plains Cree.",
    },
    "MEETCREE1981": {
        "label": "Wolfart & Carroll 1981, Meet Cree: A Guide to the Cree Language (2nd ed.)",
        "url": "https://archive.org/details/uap_9781772124125",
        "licence": "University of Alberta Press; open access on archive.org",
        "note": "45 key rows.",
    },
    "OXFORD2019": {
        "label": "Oxford, Algonquian (Routledge handbook chapter)",
        "url": "https://home.cc.umanitoba.ca/~oxfordwr/papers/Oxford_Algonquian_Routledge.pdf",
        "licence": "© the author; PDF publicly posted",
        "note": "10 key rows; includes the Swampy Cree rows.",
    },
    "BLOOMFIELD1934": {
        "label": "Bloomfield 1934, Plains Cree Texts",
        "url": "https://archive.org/details/rosettaproject_crk_book-1",
        "licence": "Public domain",
        "note": "753 unsplit forms; no boundary rows.",
    },
    "WOLVENGREY": {
        "label": "Wolvengrey, Cree: Words / itwêwina",
        "url": "https://itwewina.altlab.app/",
        "licence": "Dictionary data © Arok Wolvengrey / University of Regina Press",
        "note": "11 FST-lineage rows, deliberately not part of the key.",
    },
    "UNIMORPH_CRE": {
        "label": "UniMorph cre (Plains Cree)",
        "url": "https://github.com/unimorph/cre",
        "licence": "CC BY-SA 3.0",
        "note": "9,577 rows, 6,443 unique forms, no morpheme boundary annotation; zero benchmark overlap. Not usable as a boundary key.",
    },
}

DATASETS: dict[str, dict[str, Any]] = {
    "benchmark": {
        "label": "FST-validated held-out benchmark",
        "path": "data/gold/gold_heldout_benchmark.jsonl",
        "rows": 1578,
        "role": "evaluation",
        "method": "method-fst",
    },
    "gold-train": {
        "label": "FST-verified training types",
        "path": "data/gold/gold_train_types.jsonl.gz",
        "rows": 23568,
        "role": "training",
        "method": "method-fst",
    },
    "human-key": {
        "label": "Human-authored printed-splitting key (v2)",
        "path": "data/human_key/cree_splits_v2.csv",
        "rows": 903,
        "role": "evaluation and evidence",
        "method": "method-human",
    },
    "inventory": {
        "label": "FST morph surface inventory",
        "path": "results/train_morph_counts.json",
        "rows": 7559,
        "role": "inventory",
        "method": "method-fst",
    },
    "morph-vocab": {
        "label": "Top 600 morph surfaces by token frequency",
        "path": "results/morph_vocab.json",
        "rows": 600,
        "role": "inventory excerpt",
        "method": "method-fst",
    },
    "allomorph-clusters": {
        "label": "Surface-clustering exploratory output",
        "path": "results/allomorph_clusters.json",
        "rows": 499,
        "role": "exploratory analysis",
        "method": "method-surface-clustering",
    },
    "figures": {
        "label": "Published composition-bucket aggregates",
        "path": "website/assets/data/figures.json",
        "rows": 1578,
        "role": "analysis aggregate",
        "method": "method-bucket",
    },
    "unimorph": {
        "label": "UniMorph cre (external comparison)",
        "path": "data/external/unimorph_cre.tsv",
        "rows": 9577,
        "role": "external comparison, no boundaries",
        "method": "method-external",
    },
}

DATASET_LABELS = {iri("dataset", did): d["label"] for did, d in DATASETS.items()}
SOURCE_LABELS = {iri("source", sid): s["label"] for sid, s in SOURCES.items()}

METHODS: dict[str, dict[str, str]] = {
    "method-fst": {
        "label": "GiellaLT analyser-crk",
        "kind": "analyser",
        "note": "Hand-built finite-state analyser; not an unsupervised model trained by this project.",
        "url": "https://github.com/giellalt/lang-crk",
    },
    "method-human": {
        "label": "Human printed split",
        "kind": "human",
        "note": "A boundary printed by a human author or isolated in a paradigm table, mechanically checked to concatenate to the printed word.",
    },
    "method-bucket": {
        "label": "FST-attested composition bucket",
        "kind": "analysis",
        "note": "The deterministic partition used by the project's reuse analysis.",
    },
    "method-surface-clustering": {
        "label": "Surface clustering",
        "kind": "clustering",
        "note": "Machine clustering of surfaces; exploratory, not validated allomorphy.",
    },
    "method-bpe": {
        "label": "BPE",
        "kind": "statistical",
        "note": "Dictionary-free byte-pair encoding baseline.",
    },
    "method-unigram": {
        "label": "Unigram LM",
        "kind": "statistical",
        "note": "Dictionary-free unigram tokenizer baseline.",
    },
    "method-morfessor": {
        "label": "Morfessor",
        "kind": "statistical",
        "note": "Unsupervised segmentation baseline.",
    },
    "method-samds": {
        "label": "SAMDS",
        "kind": "statistical",
        "note": "Dictionary-free segmentation baseline evaluated by the project.",
    },
    "method-validation": {
        "label": "Human audit / validation",
        "kind": "validation",
        "note": "The audit status recorded in the human key; it validates rows, not all inventory surfaces.",
    },
}

STATUS = {
    "observed": "crm:statusObserved",
    "analyser": "crm:statusAnalyserDerived",
    "human": "crm:statusHumanAttested",
    "induced": "crm:statusInduced",
    "experiment": "crm:statusExperimentDerived",
    "unverified": "crm:statusUnverified",
    "contested": "crm:statusContested",
    "rejected": "crm:statusRejected",
}

DIALECTS = {
    "Plains Cree": "crm:dialectPlains",
    "Woods Cree": "crm:dialectWoods",
    "Swampy Cree": "crm:dialectSwampy",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_train() -> list[dict[str, Any]]:
    with gzip.open(GOLD_TRAIN, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def orthography(s: str) -> str:
    syll = any("\u1400" <= ch <= "\u167f" for ch in s)
    latin = any(ch.isalpha() and not ("\u1400" <= ch <= "\u167f") for ch in s)
    if syll and latin:
        return "crm:orthographyMixed"
    if syll:
        return "crm:orthographySyllabics"
    if latin:
        return "crm:orthographySRO"
    return "crm:orthographyUnknown"


def position(idx: int, n: int) -> str:
    if n == 1:
        return "crm:positionOnly"
    if idx == 0:
        return "crm:positionInitial"
    if idx == n - 1:
        return "crm:positionFinal"
    return "crm:positionMedial"


def bucket_for(morphs: list[str], train_morph_set: set[str]) -> str:
    if len(morphs) == 1:
        return "monomorphemic"
    suffix_known = morphs[-1] in train_morph_set
    stem_known = [m in train_morph_set for m in morphs[:-1]]
    if suffix_known and all(stem_known):
        return "both_known"
    if suffix_known:
        return "suffix_only"
    if any(stem_known):
        return "stem_only"
    return "neither"


BUCKETS = {
    "monomorphemic": "crm:bucketMonomorphemic",
    "both_known": "crm:bucketBothKnown",
    "suffix_only": "crm:bucketSuffixOnly",
    "stem_only": "crm:bucketStemOnly",
    "neither": "crm:bucketNeither",
}


def audit_evidence_status(status: str) -> str:
    if status in {"verified_exact", "citation_corrected", "corrected", "reconstructed_from_table"}:
        return "human"
    if status in {"not_cree", "duplicate"}:
        return "rejected"
    return "contested"


def add_surface(g: Graph, surface: str, dialect: str) -> str:
    s = iri("surface", f"{dialect}|{surface}")
    g.node(s, "crm:SurfaceString", label=surface, label_lang="crk",
           writtenRep=g.text(surface, "crk"),
           hasOrthography=g.ref(orthography(surface)),
           hasDialect=g.ref(DIALECTS[dialect]))
    return s


def add_word(g: Graph, word: str, dialect: str, dataset: str) -> str:
    wid = iri("word", f"{dialect}|{word}")
    g.node(wid, "crm:WordForm", label=word, label_lang="crk",
           hasSurfaceString=g.ref(add_surface(g, word, dialect)),
           hasDialect=g.ref(DIALECTS[dialect]),
           inDataset=g.ref(iri("dataset", dataset)),
           attestedInTraining=(dataset == "gold-train"),
           isUnseenInTraining=(dataset == "benchmark"))
    return wid


def add_evidence(g: Graph, key: str, method: str, dataset: str, status: str,
                 source: str | None = None, note: str | None = None,
                 supports: str | None = None) -> str:
    eid = iri("evidence", key)
    g.node(eid, "crm:EvidenceRecord", label=f"Evidence {key}",
           evidenceStatus=g.ref(STATUS[status]),
           producedBy=g.ref(iri("method", method)),
           usedDataset=g.ref(iri("dataset", dataset)),
           derivedFrom=g.ref(source or iri("dataset", dataset)))
    if note:
        g.add(eid, "rdfs:comment", g.text(note, "en"))
    if supports:
        g.add(eid, "crm:supports", g.ref(supports))
    return eid


def add_component(g: Graph, seg: str, word: str, idx: int, total: int,
                  part: str, dialect: str, surface_id: str,
                  start: int, end: int) -> str:
    cid = iri("component", f"{seg}|{idx}")
    g.node(cid, "crm:SegmentationComponent", label=part, label_lang="crk",
           hasSurfaceString=g.ref(add_surface(g, part, dialect)),
           componentIndex=idx,
           startOffset=start,
           endOffset=end,
           componentOf=g.ref(seg),
           componentSurface=g.ref(surface_id),
           surfacePosition=g.ref(position(idx, total)),
           attestedInTraining=False)
    return cid


def build_graph(include_training: bool = False) -> tuple[Graph, dict[str, Any]]:
    g = Graph()
    benchmark = load_jsonl(GOLD_BENCH)
    train = load_train()
    train_morphs = {r["morph"]: r["count"] for r in load_json(TRAIN_COUNTS)}
    train_morph_set = set(train_morphs)
    with KEY_V2.open(encoding="utf-8") as fh:
        key_rows = list(csv.DictReader(fh))
    allomorph = load_json(ALLOMORPH)
    figures = load_json(FIGURES)
    gold_stats = load_json(GOLD_STATS)
    human_stats = load_json(HUMAN_STATS)

    # Ontology metadata node.
    graph_id = iri("graph", VERSION)
    g.node(graph_id, "owl:Ontology",
           label=f"Plains Cree morphology knowledge graph {VERSION}")
    g.add(graph_id, "owl:versionInfo", VERSION)
    g.add(graph_id, "dcterms:created", g.text(BUILT, None))
    g.add(graph_id, "rdfs:comment", g.text(
        "Generated from released artefacts. The graph does not assert a "
        "validated morpheme for any inventory surface; see crm:ValidatedMorpheme.",
        "en"))
    g.add(graph_id, "owl:versionIRI", g.ref(
        "https://haaaarsh4.github.io/cree-morphology-research/ontology/1.0.0"))

    # Vocabulary nodes.
    for did, d in [
        ("plains", ("Plains Cree", "crk")), ("woods", ("Woods Cree", "cwd")),
        ("swampy", ("Swampy Cree", "csw")),
    ]:
        g.node(f"crm:dialect{did.capitalize()}", "crm:Dialect",
               label=d[0], **{"skos:notation": d[1]})
    for pid, label in [("initial", "initial"), ("medial", "medial"),
                       ("final", "final"), ("only", "only")]:
        g.node(f"crm:position{pid.capitalize()}", "crm:SurfacePosition", label=label)
    for oid, label in [("SRO", "Standard Roman Orthography"),
                       ("Syllabics", "Cree syllabics"),
                       ("Mixed", "mixed"), ("Unknown", "unknown")]:
        g.node(f"crm:orthography{oid}", "crm:Orthography", label=label)
    for bid, label in [("Monomorphemic", "monomorphemic"), ("BothKnown", "both_known"),
                       ("SuffixOnly", "suffix_only"), ("StemOnly", "stem_only"),
                       ("Neither", "neither")]:
        g.node(f"crm:bucket{bid}", "crm:CompositionBucket", label=label)
    for sid, label in [("Observed", "observed"), ("AnalyserDerived", "analyser-derived"),
                       ("HumanAttested", "human-attested"), ("Induced", "induced"),
                       ("ExperimentDerived", "experiment-derived"), ("Unverified", "unverified"),
                       ("Contested", "contested"), ("Rejected", "rejected")]:
        g.node(f"crm:status{sid}", "crm:EvidenceStatus", label=label)

    # Datasets, sources, methods.
    for did, d in DATASETS.items():
        g.node(iri("dataset", did), "crm:Dataset", label=d["label"],
               datasetName=d["label"], datasetPath=d["path"], datasetRows=d["rows"])
    for sid, s in SOURCES.items():
        g.node(iri("source", sid), "crm:SourceDocument", label=s["label"],
               sourceId=sid,
               **{"rdfs:seeAlso": g.ref(s["url"]),
                  "dcterms:license": g.text(s["licence"], "en"),
                  "rdfs:comment": g.text(s["note"], "en")})
    for mid, m in METHODS.items():
        g.node(iri("method", mid), "crm:AnalysisMethod", label=m["label"],
               methodName=m["label"], methodKind=m["kind"],
               methodDescription=g.text(m["note"], "en"))
        if m.get("url"):
            g.add(iri("method", mid), "rdfs:seeAlso", g.ref(m["url"]))

    # Research questions and experiment references.
    for qid, label, question in [
        ("discovery", "Discovery", "Can reusable morphological structure be discovered from raw Plains Cree text without a dictionary or annotated segmentation?"),
        ("reuse", "Reuse", "Can learned components be reused in combinations that never appeared in training?"),
        ("modelling", "Modelling", "Does representing morphological structure improve language-model performance, including on unseen forms?"),
    ]:
        g.node(iri("question", qid), "crm:ResearchQuestion", label=label,
               rdfs_comment=g.text(question, "en"))
    for eid, label, q, result in [
        ("e16", "E16–E19 dictionary-free structure", "discovery",
         "Dictionary-free arms are evaluated on boundary F1 and language modelling; their pieces are not morphemes."),
        ("e21", "E21 three questions", "reuse",
         "The 1,578-item benchmark partitions into 395 monomorphemic, 731 both_known, 437 suffix_only and 15 stem_only items."),
        ("e25", "E25 UniMorph external check", "reuse",
         "UniMorph cre has 9,577 rows but no boundary annotation and zero overlap with the 1,578-item benchmark; it cannot grade segmentation."),
        ("e26", "E26 human-key boundary evaluation", "modelling",
         "On cree_splits.csv, the FST analyses 297 of 463 Plains words (coverage 0.6415) and reaches boundary F1 0.8804 on analysed words; 166 words have no analysis. This is not independent validation."),
        ("e31", "E31 lineage-independent key check", "modelling",
         "The lineage-independent subset is reported separately; the human key is not treated as a single homogeneous gold standard."),
        ("e32", "E32 side-feature follow-up", "modelling",
         "Whole-word side-feature arms are provisional because the side features use whole-word SAMDS segmentation and do not exclude lookahead."),
    ]:
        g.node(iri("experiment", eid), "crm:Experiment", label=label,
               experimentId=eid, experimentQuestion=g.text(q, "en"),
               experimentResult=g.text(result, "en"))
        experiment_dataset = {
            "e25": "unimorph",
            "e26": "human-key",
            "e31": "human-key",
            "e16": "benchmark",
            "e21": "benchmark",
            "e32": "benchmark",
        }.get(eid, "benchmark")
        g.add(iri("experiment", eid), "crm:derivedFrom", g.ref(iri("dataset", experiment_dataset)))

    # Human-key source documents and validation record.
    g.node(iri("validation", "human-key-audit"), "crm:ValidationRecord",
           label="Human-key audit status",
           validationKind="source audit",
           validationOutcome="Rows carry verified_exact, citation_corrected, unsupported_split, not_cree and related statuses; the graph preserves each row's status.")
    g.node(iri("validation", "fst-not-independent"), "crm:ValidationRecord",
           label="FST is not independent validation",
           validationKind="epistemic boundary",
           validationOutcome="Analyser output is not counted as human validation or as a validated morpheme.")

    # Inventory surfaces. Candidates are generated from all 7,559 surfaces, but
    # only surfaces with >= 2 training types are presented as candidates.
    counts: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"types": 0, "tokens": 0, "initial": 0, "medial": 0,
                 "final": 0, "only": 0})
    surface_words: dict[str, set[str]] = collections.defaultdict(set)
    for row in train:
        ms = row["morphs"]
        for i, m in enumerate(ms):
            c = counts[m]
            c["types"] += 1
            c["tokens"] += int(row.get("count", 1))
            p = position(i, len(ms)).split("position", 1)[-1].lower()
            c[p] += 1
            surface_words[m].add(row["word"])

    # If a surface occurs in the benchmark/key but is not in the training
    # inventory, it still needs a node and an occurrence, but no frequency claim.
    def ensure_surface(surface: str, dialect: str = "Plains Cree") -> str:
        sid = iri("surface", f"{dialect}|{surface}")
        if sid not in g.nodes:
            add_surface(g, surface, dialect)
        return sid

    for m, c in counts.items():
        sid = ensure_surface(m)
        g.node(sid, "crm:MorphemeSurface", label=m, label_lang="crk",
               hasSurfaceString=g.ref(add_surface(g, m, "Plains Cree")),
               surfaceFrequency=c["tokens"],
               typeFrequency=c["types"],
               initialCount=c["initial"],
               medialCount=c["medial"],
               finalCount=c["final"],
               onlyCount=c["only"],
               attestedInTraining=True)
        if c["types"] >= 2:
            cid = iri("candidate", m)
            g.node(cid, "crm:CandidateMorpheme", label=m, label_lang="crk",
                   hasSurfaceString=g.ref(add_surface(g, m, "Plains Cree")),
                   basedOnSurface=g.ref(sid),
                   candidateStatus="unvalidated",
                   candidateBasis="FST inventory surface with >= 2 training word types")
            g.add(sid, "crm:hasCandidate", g.ref(cid))

    # Benchmark words and FST segmentations.
    benchmark_buckets = collections.Counter()
    benchmark_surfaces: set[str] = set()
    for row in benchmark:
        word = nfc(row["word"])
        morphs = [nfc(m) for m in row["morphs"]]
        wid = add_word(g, word, "Plains Cree", "benchmark")
        seg = iri("segmentation", f"benchmark|{word}")
        ev = add_evidence(g, f"benchmark|{word}", "method-fst", "benchmark",
                          "analyser", source=iri("dataset", "benchmark"),
                          note=row.get("analysis", ""), supports=seg)
        bucket = bucket_for(morphs, train_morph_set)
        benchmark_buckets[bucket] += 1
        bench_sid = ensure_surface(word)
        bsn = g.nodes[bench_sid]
        if "crm:surfaceFrequency" not in bsn:
            g.add(bench_sid, "crm:surfaceFrequency", 0)
            g.add(bench_sid, "crm:typeFrequency", 0)
        if "crm:attestedInTraining" not in bsn:
            g.add(bench_sid, "crm:attestedInTraining", False)
        g.node(seg, ["crm:Segmentation", "crm:BenchmarkSegmentation"],
               label=row.get("segmented", ""), label_lang="crk",
               segments=g.ref(wid),
               hasEvidence=g.ref(ev),
               hasMethod=g.ref(iri("method", "method-fst")),
               usedDataset=g.ref(iri("dataset", "benchmark")),
               hasCompositionBucket=g.ref(BUCKETS[bucket]),
               attestedInTraining=False)
        g.add(wid, "crm:hasSegmentation", g.ref(seg))
        g.add(wid, "crm:hasCompositionBucket", g.ref(BUCKETS[bucket]))
        g.add(wid, "crm:hasEvidence", g.ref(ev))
        if row.get("lemma"):
            lemma = iri("lemma", f"{row['lemma']}|{row.get('pos', '')}")
            g.node(lemma, "crm:LexicalEntry", label=row["lemma"],
                   rdfs_comment=g.text("Analyser-supplied lemma; no dictionary sense is asserted.", "en"))
            g.add(wid, "crm:hasLemma", g.ref(lemma))
        if row.get("pos"):
            pos = iri("pos", row["pos"])
            g.node(pos, "crm:PartOfSpeech", label=row["pos"], tagCode=row["pos"])
            g.add(wid, "crm:hasPartOfSpeech", g.ref(pos))
        for tag in (row.get("analysis", "").split("+")[1:] if row.get("analysis") else []):
            tid = iri("tag", tag)
            g.node(tid, "crm:AnalysisTag", label=tag, tagCode=tag)
            g.add(wid, "crm:hasAnalysisTag", g.ref(tid))
        offsets = []
        pos_at = 0
        for i, m in enumerate(morphs):
            start, end = pos_at, pos_at + len(m)
            sid = ensure_surface(m)
            if m in train_morph_set:
                g.add(sid, "crm:attestedInTraining", True)
            cid = add_component(g, seg, word, i, len(morphs), m, "Plains Cree",
                                sid, start, end)
            g.add(seg, "crm:containsComponent", g.ref(cid))
            g.add(seg, "crm:hasComponentSurface", g.ref(sid))
            benchmark_surfaces.add(m)
            offsets.append([start, end])
            pos_at = end
        if pos_at != len(word):
            raise ValueError(f"benchmark offsets do not join: {word}")

    # Training word forms: optional. The released graph otherwise keeps the
    # training evidence as aggregate surface frequencies, which is enough for
    train_word_count = 0
    if include_training:
        for row in train:
            word = nfc(row["word"])
            wid = add_word(g, word, "Plains Cree", "gold-train")
            train_word_count += 1
            g.add(wid, "crm:wordFrequency", int(row.get("count", 1)))
            morphs = [nfc(m) for m in row["morphs"]]
            seg = iri("segmentation", f"train|{word}")
            ev = add_evidence(g, f"train|{word}", "method-fst", "gold-train",
                              "analyser", source=iri("dataset", "gold-train"),
                              note=row.get("analysis", ""), supports=seg)
            g.node(seg, "crm:Segmentation", label=row.get("segmented", ""),
                   segments=g.ref(wid), hasEvidence=g.ref(ev),
                   hasMethod=g.ref(iri("method", "method-fst")),
                   usedDataset=g.ref(iri("dataset", "gold-train")))
            g.add(wid, "crm:hasSegmentation", g.ref(seg))
            g.add(wid, "crm:hasEvidence", g.ref(ev))
            if row.get("lemma"):
                lemma = iri("lemma", f"{row['lemma']}|{row.get('pos', '')}")
                g.node(lemma, "crm:LexicalEntry", label=row["lemma"])
                g.add(wid, "crm:hasLemma", g.ref(lemma))
            if row.get("pos"):
                pos = iri("pos", row["pos"])
                g.node(pos, "crm:PartOfSpeech", label=row["pos"], tagCode=row["pos"])
                g.add(wid, "crm:hasPartOfSpeech", g.ref(pos))
            start = 0
            for i, m in enumerate(morphs):
                sid = ensure_surface(m)
                cid = add_component(g, seg, word, i, len(morphs), m, "Plains Cree",
                                    sid, start, start + len(m))
                g.add(seg, "crm:containsComponent", g.ref(cid))
                g.add(seg, "crm:hasComponentSurface", g.ref(sid))
                start += len(m)
            if start != len(word):
                raise ValueError(f"training offsets do not join: {word}")

    # Human key rows. Every row is a segmentation with its own evidence and
    # audit status; dialects are never merged.
    key_counts = collections.Counter()
    key_status = collections.Counter()
    key_sources = collections.Counter()
    for row in key_rows:
        word = nfc(row["word"])
        dialect = row["dialect"] or "Plains Cree"
        parts = [nfc(p) for p in row["split"].split("|") if p]
        if "".join(parts) != word:
            raise ValueError(f"human key does not join: {row['row_id']} {word}")
        wid = add_word(g, word, dialect, "human-key")
        seg = iri("segmentation", f"key|{row['row_id']}")
        status = audit_evidence_status(row.get("audit_status", ""))
        source_ids = [s for s in row.get("source_id", "").split(";") if s]
        source_id = source_ids[0] if source_ids else "UNKNOWN"
        if source_id not in SOURCES:
            g.node(iri("source", source_id), "crm:SourceDocument",
                   label=source_id, sourceId=source_id,
                   **{"rdfs:comment": g.text("Unresolved source id in the human key.", "en")})
        ev = add_evidence(g, f"key|{row['row_id']}", "method-human", "human-key",
                          status, source=iri("source", source_id),
                          note=row.get("audit_note") or row.get("page_or_table", ""),
                          supports=seg)
        g.node(seg, ["crm:Segmentation", "crm:HumanKeyRow"],
               label=row.get("split", ""), label_lang="crk",
               segments=g.ref(wid),
               hasEvidence=g.ref(ev),
               hasMethod=g.ref(iri("method", "method-human")),
               usedDataset=g.ref(iri("dataset", "human-key")),
               hasSourceDocument=g.ref(iri("source", source_id)),
               hasDialect=g.ref(DIALECTS.get(dialect, "crm:dialectPlains")),
               hasAuditStatus=row.get("audit_status", ""),
               splitType=row.get("split_type", ""),
               evidenceKind=row.get("evidence_kind", ""),
               lineage=row.get("lineage", ""),
               confidence=row.get("confidence", ""),
               rowId=row.get("row_id", ""),
               page=row.get("page_or_table", ""))
        g.add(wid, "crm:hasSegmentation", g.ref(seg))
        g.add(wid, "crm:hasEvidence", g.ref(ev))
        g.add(wid, "crm:hasDialect", g.ref(DIALECTS.get(dialect, "crm:dialectPlains")))
        if row.get("gloss"):
            gloss = iri("gloss", row["gloss"])
            g.node(gloss, "crm:Gloss", label=row["gloss"],
                   glossText=row["gloss"])
            g.add(wid, "crm:hasGloss", g.ref(gloss))
        if row.get("word_class"):
            pos = iri("pos", row["word_class"])
            g.node(pos, "crm:PartOfSpeech", label=row["word_class"],
                   tagCode=row["word_class"])
            g.add(wid, "crm:hasPartOfSpeech", g.ref(pos))
        for sid in source_ids:
            if sid not in SOURCES:
                g.node(iri("source", sid), "crm:SourceDocument", label=sid, sourceId=sid)
            g.add(wid, "crm:hasSourceDocument", g.ref(iri("source", sid)))
            key_sources[sid] += 1
        start = 0
        for i, part in enumerate(parts):
            sid = ensure_surface(part, dialect)
            cid = add_component(g, seg, word, i, len(parts), part, dialect,
                                sid, start, start + len(part))
            g.add(seg, "crm:containsComponent", g.ref(cid))
            g.add(seg, "crm:hasComponentSurface", g.ref(sid))
            start += len(part)
        key_counts[(dialect, row.get("row_id"))] += 1
        key_status[row.get("audit_status", "")] += 1
        g.add(wid, "crm:attestedInTraining", False)

    # Surface clusters: record as exploratory, never as allomorphs.
    for n, cluster in enumerate(allomorph.get("largest_clusters", [])):
        members = cluster.get("members") or cluster.get("surfaces") or []
        if not members:
            continue
        cid = iri("cluster", f"{n}|{','.join(members[:3])}")
        g.node(cid, "crm:SurfaceCluster", label=" / ".join(members[:4]),
               clusterSize=cluster.get("size", len(members)),
               clusterStatus="exploratory, not validated allomorphy")
        for m in members:
            sid = ensure_surface(m)
            g.add(sid, "crm:memberOfCluster", g.ref(cid))
            g.add(cid, "crm:hasClusterMember", g.ref(sid))

    # Composition buckets: computed from the released benchmark, then checked
    # against the published aggregate. The graph keeps the computed counts and
    expected = {k: int(v) for k, v in figures["composition"]["items"].items()}
    computed = {k: int(benchmark_buckets[k]) for k in BUCKETS}
    if computed != expected:
        raise ValueError(f"composition buckets changed: computed={computed} expected={expected}")
    for b, n in computed.items():
        g.add(BUCKETS[b], "crm:compositionItems", n)
    g.node(iri("bucket-summary", VERSION), "crm:CompositionBucket",
           label="benchmark composition summary",
           rdfs_comment=g.text(json.dumps(computed, sort_keys=True), "en"))

    # Graph-level research analysis. These are computed structural facts about
    # the released graph, not claims about Cree grammar.
    degree: dict[str, int] = collections.Counter()
    word_edges: dict[str, set[str]] = collections.defaultdict(set)
    for node in g.nodes.values():
        nid = node["@id"]
        for c in _as_list(node.get("crm:containsComponent")):
            cid = c.get("@id") if isinstance(c, dict) else c
            if cid and cid in g.nodes and "crm:SegmentationComponent" in _types(g.nodes[cid]):
                seg = node
                w = _one(seg.get("crm:segments"))
                if w:
                    wid = w["@id"]
                    s = _one(g.nodes[cid].get("crm:componentSurface"))
                    if s:
                        sid = s["@id"]
                        word_edges[wid].add(sid)
                        degree[sid] += 1
                        degree[wid] += 1

    surface_degree = {k: v for k, v in degree.items() if k in g.nodes and
                      "crm:MorphemeSurface" in _types(g.nodes[k])}
    top_surfaces = sorted(surface_degree.items(), key=lambda kv: (-kv[1], g.nodes[kv[0]].get("rdfs:label", {}).get("@value", "")))[:40]

    # Bipartite connected components over released words and surfaces.
    adj: dict[str, set[str]] = collections.defaultdict(set)
    for w, ss in word_edges.items():
        for s in ss:
            adj[w].add(s)
            adj[s].add(w)
    seen: set[str] = set()
    comps: list[int] = []
    for nid in adj:
        if nid in seen:
            continue
        stack = [nid]
        seen.add(nid)
        size = 0
        while stack:
            cur = stack.pop()
            size += 1
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(size)
    comps.sort(reverse=True)
    isolates = sum(1 for w, ss in word_edges.items() if not ss)

    # Reuse positions and ambiguous surfaces.
    positions = collections.defaultdict(set)
    for node in g.nodes.values():
        if "crm:SegmentationComponent" not in _types(node):
            continue
        s = _one(node.get("crm:componentSurface"))
        p = _one(node.get("crm:surfacePosition"))
        if s and p:
            positions[s["@id"]].add(p["@id"].rsplit("#", 1)[-1])
    multi_position = sum(1 for v in positions.values() if len(v) > 1)

    # Co-occurrence in benchmark words: descriptive only.
    cooc = collections.Counter()
    for w, ss in word_edges.items():
        if not any("benchmark" in str(g.nodes[s].get("crm:inDataset", "")) for s in [w]):
            # word_edges covers key + benchmark; restrict to benchmark dataset
            if not any("benchmark" in json.dumps(g.nodes[w].get("crm:inDataset", {})) for _ in [0]):
                continue
        ordered = sorted(ss)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                cooc[(a, b)] += 1

    review = build_review_queue(g)
    ledger: collections.Counter[tuple[str, str, str]] = collections.Counter()
    for n in g.nodes.values():
        if "crm:EvidenceRecord" not in _types(n):
            continue
        method = _one(n.get("crm:producedBy"))
        status = _one(n.get("crm:evidenceStatus"))
        dataset = _one(n.get("crm:usedDataset"))
        m = g.nodes.get(method["@id"], {}) if method else {}
        s = g.nodes.get(status["@id"], {}) if status else {}
        d = g.nodes.get(dataset["@id"], {}) if dataset else {}
        ledger[(m.get("rdfs:label", {}).get("@value", "unknown"),
                s.get("rdfs:label", {}).get("@value", "unknown"),
                d.get("rdfs:label", {}).get("@value", "unknown"))] += 1
    evidence_ledger = [
        {"method": m, "status": s, "dataset": d, "records": n}
        for (m, s, d), n in sorted(ledger.items(), key=lambda x: (-x[1], x[0]))
    ]
    summary = {
        "version": VERSION,
        "built": BUILT,
        "scope": "released benchmark + human key + FST inventory + aggregate training attestations",
        "include_training_word_nodes": include_training,
        "counts": {
            "jsonld_nodes": len(g.nodes),
            "jsonld_edges": sum(len(_as_list(v)) for n in g.nodes.values() for k, v in n.items() if k.startswith("crm:")),
            "benchmark_words": len(benchmark),
            "benchmark_rows": len(benchmark),
            "human_key_rows": len(key_rows),
            "human_key_plains_rows": sum(1 for r in key_rows if r["dialect"] == "Plains Cree"),
            "human_key_woods_rows": sum(1 for r in key_rows if r["dialect"] == "Woods Cree"),
            "human_key_swampy_rows": sum(1 for r in key_rows if r["dialect"] == "Swampy Cree"),
            "human_key_plains_words": len({r["word"] for r in key_rows if r["dialect"] == "Plains Cree"}),
            "gold_train_types": len(train),
            "inventory_surfaces": len(train_morphs),
            "candidate_morphemes": sum(1 for n in g.nodes.values() if "crm:CandidateMorpheme" in _types(n)),
            "validated_morphemes": sum(1 for n in g.nodes.values() if "crm:ValidatedMorpheme" in _types(n)),
            "training_word_nodes": train_word_count,
            "surface_clusters": sum(1 for n in g.nodes.values() if "crm:SurfaceCluster" in _types(n)),
        },
        "composition": computed,
        "composition_expected": expected,
        "benchmark_surface_overlap": {
            "benchmark_morph_surfaces": len(benchmark_surfaces),
            "seen_in_training_inventory": sum(1 for s in benchmark_surfaces if s in train_morph_set),
            "unseen_in_training_inventory": sum(1 for s in benchmark_surfaces if s not in train_morph_set),
        },
        "graph_analysis": {
            "bipartite_components": len(comps),
            "largest_component_nodes": comps[0] if comps else 0,
            "median_component_nodes": _median(comps),
            "isolated_words": isolates,
            "surfaces_with_multiple_positions": multi_position,
            "top_shared_surfaces": [
                {"surface": g.nodes[sid].get("rdfs:label", {}).get("@value", ""),
                 "id": sid, "degree": d,
                 "type_frequency": _one(g.nodes[sid].get("crm:typeFrequency")),
                 "surface_frequency": _one(g.nodes[sid].get("crm:surfaceFrequency"))}
                for sid, d in top_surfaces
            ],
            "top_cooccurrences": [
                {"a": g.nodes[a].get("rdfs:label", {}).get("@value", ""),
                 "b": g.nodes[b].get("rdfs:label", {}).get("@value", ""),
                 "count": n, "a_id": a, "b_id": b}
                for (a, b), n in cooc.most_common(12)
            ],
        },
        "evidence": {
            "ledger": evidence_ledger,
            "by_status": dict(collections.Counter(x["status"] for x in evidence_ledger for _ in range(x["records"]))),
            "by_method": dict(collections.Counter(x["method"] for x in evidence_ledger for _ in range(x["records"]))),
        },
        "human_key": {
            "by_dialect": dict(collections.Counter(r["dialect"] for r in key_rows)),
            "by_audit_status": dict(key_status),
            "by_source": dict(key_sources),
            "by_confidence": dict(collections.Counter(r["confidence"] for r in key_rows)),
            "by_lineage": dict(collections.Counter(r["lineage"] for r in key_rows)),
        },
        "sources": [
            {"id": sid, "iri": iri("source", sid), **s} for sid, s in SOURCES.items()
        ],
        "methods": [
            {"id": mid, **m} for mid, m in METHODS.items()
        ],
        "datasets": [
            {"id": did, "iri": iri("dataset", did), **d} for did, d in DATASETS.items()
        ],
        "ontology": {
            "iri": "https://haaaarsh4.github.io/cree-morphology-research/ontology",
            "version_iri": "https://haaaarsh4.github.io/cree-morphology-research/ontology/1.0.0",
            **_ontology_counts(),
            "note": "Every graph assertion is reified through crm:EvidenceRecord. The released graph contains zero crm:ValidatedMorpheme instances.",
        },
        "review_queue": {
            "path": "data/ontology/review_queue.json",
            "pending": len(review["items"]),
            "note": "A deterministic queue for human or LLM-assisted review. Nothing in it is a validated fact.",
        },
        "limitations": [
            "The FST is a hand-built analyser, not an independent validation of Cree morphology.",
            "Human-key rows are printed splits, not lexical entries or validated morphemes.",
            "The FST inventory has incomplete coverage; 166 Plains key words have no analysis in the released evaluation.",
            "Surface clusters are exploratory and are not modelled as allomorphy.",
            "Co-occurrence is descriptive and does not establish a morpheme, word family, or rule.",
            "Woods and Swampy Cree rows remain separate; they are never pooled with Plains Cree.",
        ],
    }
    return g, summary


def _ontology_counts() -> dict[str, int]:
    """Count declared classes/properties/shapes without adding a parser dependency."""
    path = ROOT / "ontology/cree-morphology.ttl"
    shapes_path = ROOT / "ontology/shapes.ttl"
    if not path.exists():
        return {"classes": 0, "properties": 0, "shapes": 0}
    import re
    text = path.read_text(encoding="utf-8")
    classes = len(re.findall(r"\n\s*a owl:Class", text))
    props = len(re.findall(r"\n\s*a owl:(?:Object|Datatype)Property", text))
    shapes = 0
    if shapes_path.exists():
        shapes = len(re.findall(r"\n\s*a sh:NodeShape", shapes_path.read_text(encoding="utf-8")))
    return {"classes": classes, "properties": props, "shapes": shapes}


def literal_rep(node: dict[str, Any]) -> str:
    """Return a node's exact literal written representation."""
    v = _one(node.get("crm:writtenRep"))
    if isinstance(v, dict):
        return str(v.get("@value", ""))
    return str(v or "")


def build_review_queue(g: Graph) -> dict[str, Any]:
    """Create a review queue without promoting any proposal to a fact."""
    items = []
    for n in g.nodes.values():
        if "crm:CandidateMorpheme" not in _types(n):
            continue
        label = n.get("rdfs:label", {}).get("@value", "")
        surf = _one(n.get("crm:basedOnSurface"))
        sn = g.nodes.get(surf["@id"], {}) if surf else {}
        items.append({
            "kind": "candidate_morpheme",
            "id": n["@id"],
            "subject": label,
            "surface_id": surf["@id"] if surf else None,
            "type_frequency": _one(sn.get("crm:typeFrequency")),
            "surface_frequency": _one(sn.get("crm:surfaceFrequency")),
            "question": "Is this recurring FST surface a morpheme, and if so what role and category does a cited source support?",
            "current_status": _one(n.get("crm:candidateStatus")),
            "evidence": "FST inventory and training attestation only",
            "decision": "pending",
        })
    items.sort(key=lambda x: (-(x.get("type_frequency") or 0), x["subject"]))
    items = items[:80]
    for n in g.nodes.values():
        if "crm:HumanKeyRow" not in _types(n):
            continue
        audit = _one(n.get("crm:hasAuditStatus"))
        if audit in {"verified_exact", "citation_corrected", "corrected", "reconstructed_from_table"}:
            continue
        items.append({
            "kind": "human_key_row",
            "id": n["@id"],
            "subject": _one(n.get("rdfs:label", {})).get("@value", "") if isinstance(n.get("rdfs:label"), dict) else "",
            "audit_status": audit,
            "question": "Does this row survive the audit, or should it be excluded/contested?",
            "decision": "pending",
        })
    for n in g.nodes.values():
        if "crm:SurfaceCluster" not in _types(n):
            continue
        items.append({
            "kind": "surface_cluster",
            "id": n["@id"],
            "subject": n.get("rdfs:label", {}).get("@value", "") if isinstance(n.get("rdfs:label"), dict) else "",
            "cluster_status": _one(n.get("crm:clusterStatus")),
            "question": "Is this cluster genuine allomorphy, or an artefact of string/distributional similarity?",
            "decision": "pending",
        })
    return {
        "version": VERSION,
        "built": BUILT,
        "policy": "LLM or human proposals may be recorded here; only a crm:ValidationRecord can change a graph assertion.",
        "items": items,
    }


def _types(node: dict[str, Any]) -> list[str]:
    t = node.get("@type", [])
    return [t] if isinstance(t, str) else list(t)


def _as_list(v: Any) -> list[Any]:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def _one(v: Any) -> Any:
    if isinstance(v, list):
        return v[0] if v else None
    return v


def _median(xs: list[int]) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    n = len(ys)
    return float(ys[n // 2]) if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2


def compact_payload(g: Graph, summary: dict[str, Any]) -> dict[str, Any]:
    """Produce the website payload without adding any new assertion."""
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def label(n: dict[str, Any]) -> str:
        v = n.get("rdfs:label")
        if isinstance(v, dict):
            return v.get("@value", "")
        if isinstance(v, list) and v:
            return v[0].get("@value", "")
        return n["@id"].rsplit("/", 1)[-1]

    # Word nodes and their segmentations.
    for n in g.nodes.values():
        if "crm:WordForm" not in _types(n):
            continue
        wid = n["@id"]
        datasets = [d["@id"] for d in _as_list(n.get("crm:inDataset"))]
        dialect = _one(n.get("crm:hasDialect"))
        dialect_label = label(g.nodes.get(dialect["@id"], {})) if dialect else "unknown"
        bucket = _one(n.get("crm:hasCompositionBucket"))
        segs = []
        for sref in _as_list(n.get("crm:hasSegmentation")):
            sid = sref["@id"]
            sn = g.nodes.get(sid, {})
            comps = []
            for cref in _as_list(sn.get("crm:containsComponent")):
                cid = cref["@id"]
                cn = g.nodes.get(cid, {})
                ss = _one(cn.get("crm:componentSurface"))
                comps.append({
                    "part": label(g.nodes.get(_one(cn.get("crm:hasSurfaceString"))["@id"], {})),
                    "surface": ss["@id"] if ss else None,
                    "index": _one(cn.get("crm:componentIndex")),
                    "start": _one(cn.get("crm:startOffset")),
                    "end": _one(cn.get("crm:endOffset")),
                    "position": _one(cn.get("crm:surfacePosition"))["@id"].rsplit("#", 1)[-1] if _one(cn.get("crm:surfacePosition")) else None,
                })
            comps.sort(key=lambda c: c["index"] if c["index"] is not None else 0)
            method = _one(sn.get("crm:hasMethod"))
            ev = _one(sn.get("crm:hasEvidence"))
            evn = g.nodes.get(ev["@id"], {}) if ev else {}
            status = _one(evn.get("crm:evidenceStatus"))
            segs.append({
                "id": sid,
                "method": label(g.nodes.get(method["@id"], {})) if method else "unknown",
                "method_id": method["@id"] if method else None,
                "status": label(g.nodes.get(status["@id"], {})) if status else "unknown",
                "parts": comps,
                "source": _one(sn.get("crm:hasSourceDocument"))["@id"] if _one(sn.get("crm:hasSourceDocument")) else None,
                "source_id": _one(g.nodes.get(_one(sn.get("crm:hasSourceDocument"))["@id"], {}).get("crm:sourceId")) if _one(sn.get("crm:hasSourceDocument")) else None,
                "source_label": label(g.nodes.get(_one(sn.get("crm:hasSourceDocument"))["@id"], {})) if _one(sn.get("crm:hasSourceDocument")) else None,
                "audit_status": _one(sn.get("crm:hasAuditStatus")),
                "confidence": _one(sn.get("crm:confidence")),
                "split_type": _one(sn.get("crm:splitType")),
                "lineage": _one(sn.get("crm:lineage")),
                "row_id": _one(sn.get("crm:rowId")),
                "page": _one(sn.get("crm:page")),
            })
        glosses = [label(g.nodes[gr["@id"]]) for gr in _as_list(n.get("crm:hasGloss")) if gr.get("@id") in g.nodes]
        pos = [label(g.nodes[p["@id"]]) for p in _as_list(n.get("crm:hasPartOfSpeech")) if p.get("@id") in g.nodes]
        nodes[wid] = {
            "id": wid, "kind": "word", "label": label(n),
            "dialect": dialect_label,
            "dialect_id": dialect["@id"] if dialect else None,
            "datasets": datasets,
            "dataset_labels": [DATASET_LABELS.get(d, d) for d in datasets],
            "bucket": label(g.nodes.get(bucket["@id"], {})) if bucket else None,
            "segments": segs, "glosses": glosses, "pos": pos,
            "source": datasets[0] if datasets else None,
        }

    # Surfaces and candidates. Only surfaces with a candidate or a nonzero
    # training frequency are included; benchmark-only surfaces still enter.
    for n in g.nodes.values():
        types = _types(n)
        if "crm:MorphemeSurface" not in types:
            continue
        sid = n["@id"]
        cand = _one(n.get("crm:hasCandidate"))
        nodes[sid] = {
            "id": sid, "kind": "surface", "label": label(n),
            "frequency": _one(n.get("crm:surfaceFrequency")) or 0,
            "types": _one(n.get("crm:typeFrequency")) or 0,
            "positions": {
                "initial": _one(n.get("crm:initialCount")) or 0,
                "medial": _one(n.get("crm:medialCount")) or 0,
                "final": _one(n.get("crm:finalCount")) or 0,
                "only": _one(n.get("crm:onlyCount")) or 0,
            },
            "candidate": cand["@id"] if cand else None,
            "status": "analyser-derived",
        }
        if cand:
            cn = g.nodes[cand["@id"]]
            nodes[cand["@id"]] = {
                "id": cand["@id"], "kind": "candidate", "label": label(cn),
                "surface": sid, "status": _one(cn.get("crm:candidateStatus")),
                "basis": _one(cn.get("crm:candidateBasis")),
            }
            edges.append({"source": cand["@id"], "target": sid, "rel": "basedOnSurface"})

    # Word-to-surface edges from components; segmentations are appended to the
    # detail panel but not drawn as graph nodes, keeping the view readable.
    for n in g.nodes.values():
        if "crm:WordForm" not in _types(n):
            continue
        wid = n["@id"]
        seen_surfaces = set()
        for sref in _as_list(n.get("crm:hasSegmentation")):
            sn = g.nodes.get(sref["@id"], {})
            for cref in _as_list(sn.get("crm:containsComponent")):
                cn = g.nodes.get(cref["@id"], {})
                ss = _one(cn.get("crm:componentSurface"))
                if ss and ss["@id"] in nodes and ss["@id"] not in seen_surfaces:
                    seen_surfaces.add(ss["@id"])
                    edges.append({"source": wid, "target": ss["@id"], "rel": "containsComponent"})

    # Only nodes connected to the released graph are kept.
    used = {e["source"] for e in edges} | {e["target"] for e in edges}
    nodes = {k: v for k, v in nodes.items() if k in used}
    edges = [e for e in edges if e["source"] in nodes and e["target"] in nodes]

    # Degree for display and default subgraph selection.
    degree = collections.Counter()
    for e in edges:
        degree[e["source"]] += 1
        degree[e["target"]] += 1
    for nid, n in nodes.items():
        n["degree"] = degree[nid]
    top = sorted((n for n in nodes.values() if n["kind"] == "surface"),
                 key=lambda n: (-n["degree"], -n["frequency"], n["label"]))[:80]
    keep = {n["id"] for n in top}
    for e in edges:
        if e["target"] in keep and nodes[e["target"]]["kind"] == "surface":
            keep.add(e["source"])
        if e["source"] in keep and nodes[e["source"]]["kind"] == "surface":
            keep.add(e["target"])
        if e["rel"] == "basedOnSurface" and e["target"] in keep:
            keep.add(e["source"])
    sub_nodes = [nodes[k] for k in sorted(keep) if k in nodes]
    sub_edges = [e for e in edges if e["source"] in keep and e["target"] in keep]

    return {
        "meta": {
            "version": VERSION,
            "built": BUILT,
            "title": "Plains Cree morphological knowledge graph",
            "scope": summary["scope"],
            "ontology_iri": summary["ontology"]["iri"],
            "version_iri": summary["ontology"]["version_iri"],
            "counts": summary["counts"],
            "composition": summary["composition"],
            "benchmark_surface_overlap": summary["benchmark_surface_overlap"],
            "review_queue": summary["review_queue"],
            "limitations": summary["limitations"],
        },
        "metrics": summary["graph_analysis"],
        "evidence": summary["evidence"],
        "human_key": summary["human_key"],
        "sources": summary["sources"],
        "methods": summary["methods"],
        "datasets": summary["datasets"],
        "nodes": sub_nodes,
        "edges": sub_edges,
        "all_nodes": len(nodes),
        "all_edges": len(edges),
        "top_surfaces": [
            {"id": n["id"], "label": n["label"], "degree": n["degree"],
             "frequency": n["frequency"], "types": n["types"]}
            for n in top
        ],
    }


def validate_graph(g: Graph) -> list[str]:
    errors: list[str] = []
    ids = set(g.nodes)
    for nid, n in g.nodes.items():
        if not nid.startswith("https://") and not nid.startswith("crm:"):
            errors.append(f"unstable id: {nid}")
        for t in _types(n):
            if not (t.startswith("crm:") or t.startswith("owl:")):
                errors.append(f"unexpected type on {nid}: {t}")
        for k, v in n.items():
            if not k.startswith("crm:"):
                continue
            for x in _as_list(v):
                if isinstance(x, dict) and "@id" in x and x["@id"].startswith("https://"):
                    if x["@id"] not in ids:
                        errors.append(f"dangling reference {nid} {k} -> {x['@id']}")
    # Every word has exactly one segmentation in the released scope.
    for n in g.nodes.values():
        if "crm:WordForm" not in _types(n):
            continue
        if len(_as_list(n.get("crm:hasSegmentation"))) < 1:
            errors.append(f"word without segmentation: {n['@id']}")
    # Every segmentation component forms a contiguous join.
    for n in g.nodes.values():
        if "crm:Segmentation" not in _types(n):
            continue
        comps = [_one(g.nodes.get(c["@id"], {})) for c in _as_list(n.get("crm:containsComponent"))]
        comps = [g.nodes[c["@id"]] for c in _as_list(n.get("crm:containsComponent")) if c.get("@id") in g.nodes]
        comps.sort(key=lambda c: _one(c.get("crm:componentIndex")) or 0)
        expected_index = 0
        expected_offset = 0
        text = ""
        for c in comps:
            idx = _one(c.get("crm:componentIndex"))
            start = _one(c.get("crm:startOffset"))
            end = _one(c.get("crm:endOffset"))
            if idx != expected_index:
                errors.append(f"non-contiguous component index: {n['@id']}")
            if start != expected_offset:
                errors.append(f"non-contiguous offset: {n['@id']}")
            ss = g.nodes.get(_one(c.get("crm:hasSurfaceString"))["@id"], {})
            part = _one(ss.get("crm:writtenRep"))
            if isinstance(part, dict):
                part = part.get("@value")
            text += part or ""
            expected_index += 1
            expected_offset = end
        w = _one(n.get("crm:segments"))
        wn = g.nodes.get(w["@id"], {}) if w else {}
        ss = g.nodes.get(_one(wn.get("crm:hasSurfaceString"))["@id"], {}) if wn else {}
        word = _one(ss.get("crm:writtenRep"))
        if isinstance(word, dict):
            word = word.get("@value")
        if text and word and text != word:
            errors.append(f"components do not join: {n['@id']} {text!r} != {word!r}")
    # Epistemic boundary.
    for n in g.nodes.values():
        types = _types(n)
        if "crm:CandidateMorpheme" in types and "crm:ValidatedMorpheme" in types:
            errors.append(f"candidate typed as validated: {n['@id']}")
        if "crm:ValidatedMorpheme" in types and not n.get("crm:validatedBy"):
            errors.append(f"validated morpheme lacks validation: {n['@id']}")
    return errors


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-training", action="store_true",
                    help="include all 23,568 training word forms (large JSON-LD)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    g, summary = build_graph(include_training=args.include_training)
    errors = validate_graph(g)
    if errors:
        for e in errors[:30]:
            print("GRAPH ERROR:", e, file=sys.stderr)
        print(f"{len(errors)} graph errors; refusing to write", file=sys.stderr)
        return 1

    OUT_JSONLD.parent.mkdir(parents=True, exist_ok=True)
    OUT_SITE.parent.mkdir(parents=True, exist_ok=True)
    payload = g.serialize()
    # Minified JSON-LD keeps the complete released graph in a single portable
    # file without spending tens of megabytes on indentation.
    OUT_JSONLD.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review = build_review_queue(g)
    OUT_REVIEW.write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    site = compact_payload(g, summary)
    OUT_SITE.write_text(json.dumps(site, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSONLD.relative_to(ROOT)} ({OUT_JSONLD.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {OUT_SUMMARY.relative_to(ROOT)}")
    print(f"wrote {OUT_SITE.relative_to(ROOT)} ({OUT_SITE.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print("composition:", summary["composition"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
