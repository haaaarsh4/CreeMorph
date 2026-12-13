"""F18 correction: remove stray outer borders from the benchmark and fix counts."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def normalise_segmented(segmented: str) -> str:
    seg = re.sub(r"\|{2,}", "|", segmented).strip("|")
    return seg


def main() -> int:
    path = RESULTS / "unseen_form_benchmark.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    changed, details = 0, []
    for r in rows:
        seg = normalise_segmented(r["segmented"])
        morphs = [m for m in seg.split("|") if m]
        n = len(morphs) - 1
        if seg != r["segmented"] or n != r["n_morph_boundaries"]:
            details.append({"word": r["word"], "before": r["segmented"],
                            "after": seg,
                            "n_before": r["n_morph_boundaries"], "n_after": n})
        r["segmented"] = seg
        r["n_morph_boundaries"] = n
        r["length"] = len(r["word"])
        changed += int(bool(details) and details[-1]["word"] == r["word"])

    assert len(rows) == 1578, len(rows)
    assert all(len([m for m in r["segmented"].split("|") if m]) - 1
               == r["n_morph_boundaries"] for r in rows)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")

    by_word = {r["word"]: r["n_morph_boundaries"] for r in rows}
    patched = 0
    for f in sorted(RESULTS.glob("bench_*.json")):
        if f.name == "bench_summary.json":
            continue
        blob = json.loads(f.read_text())
        for row in blob.get("rows", []):
            row["n_bounds"] = by_word.get(row["word"], row["n_bounds"])
        blob["benchmark_correction_applied"] = True
        f.write_text(json.dumps(blob, ensure_ascii=False))
        patched += 1

    out = {"rows": len(rows), "rows_changed": len(details),
           "benchmark_files_patched": patched,
           "changes": details,
           "note": "Only stray outer separators and the derived boundary count "
                   "changed. Words, analyses and morph content are untouched."}
    corr_path = RESULTS / "benchmark_correction.json"
    if not details and corr_path.exists():
        # Re-running on an already-corrected file must not erase the record of
        # the original F18 changes.
        old = json.loads(corr_path.read_text(encoding="utf-8"))
        out["changes"] = old.get("changes", [])
        out["rows_changed"] = len(out["changes"])
    corr_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    summary_path = RESULTS / "unseen_form_benchmark_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["benchmark_items"] = len(rows)
        summary["by_boundaries"] = dict(sorted(
            collections.Counter(r["n_morph_boundaries"] for r in rows).items()))
        summary_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps({k: v for k, v in out.items() if k != "changes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
