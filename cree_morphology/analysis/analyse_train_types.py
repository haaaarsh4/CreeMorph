"""Analyse every training word type with the FST and cache the result."""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cree_morphology.common.fst_index import DATA, RESULTS, FSTIndex, words_of  # noqa: E402

_INDEX: FSTIndex | None = None


def _init() -> None:
    global _INDEX
    _INDEX = FSTIndex()


def _run(chunk: list[tuple[str, int]]) -> list[dict | None]:
    assert _INDEX is not None
    return [_INDEX.analyse(word) for word, _ in chunk]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    counts: collections.Counter = collections.Counter()
    with (DATA / "lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            counts.update(words_of(json.loads(line)["text"]))
    items = counts.most_common()
    print(f"{len(items):,} training types, {sum(counts.values()):,} tokens", flush=True)

    n = max(1, args.workers)
    size = (len(items) + n - 1) // n
    chunks = [items[i * size:(i + 1) * size] for i in range(n)]
    print(f"analysing with {n} workers ...", flush=True)

    with mp.Pool(n, initializer=_init) as pool:
        parts = pool.map(_run, chunks)
    results = [g for part in parts for g in part]
    print(f"lookups done in {time.time()-t0:.1f}s", flush=True)

    out = RESULTS / "train_type_gold.jsonl.gz"
    written = 0
    morph_counts: collections.Counter = collections.Counter()
    lemma_types: collections.Counter = collections.Counter()
    verified_tokens = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for (word, count), gold in zip(items, results):
            if not gold:
                continue
            fh.write(json.dumps({"word": word, "count": count,
                                 "analysis": gold["analysis"], "lemma": gold["lemma"],
                                 "segmented": gold["segmented"]},
                                ensure_ascii=False) + "\n")
            written += 1
            verified_tokens += count
            for m in gold["morphs"]:
                morph_counts[m] += count
            lemma_types[gold["lemma"]] += 1

    summary = {
        "train_types": len(items),
        "train_types_verified": written,
        "train_type_share_verified": round(written / max(1, len(items)), 4),
        "train_tokens": sum(counts.values()),
        "train_tokens_verified": verified_tokens,
        "train_token_share_verified": round(
            verified_tokens / max(1, sum(counts.values())), 4),
        "distinct_morph_surfaces": len(morph_counts),
        "distinct_lemmas": len(lemma_types),
        "seconds": round(time.time() - t0, 1),
        "workers": n,
        "note": "verified = no +Err/ analysis and exact surface reproduction by the "
                "border generator; absence means unverifiable, not non-word",
    }
    (RESULTS / "train_type_gold_summary.json").write_text(json.dumps(summary, indent=2))
    top = [{"morph": m, "count": c} for m, c in morph_counts.most_common()]
    (RESULTS / "train_morph_counts.json").write_text(json.dumps(top, ensure_ascii=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
