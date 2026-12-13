from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import collections  # noqa: E402

import cree_morphology.experiments.e28.e28_tokenizers as T  # noqa: E402
import cree_morphology.experiments.e30.e30_samds as SAMDS  # noqa: E402
from cree_morphology.experiments.e28.e28_tok import load_payload, viterbi  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
OUT = RES / "e31_tokenizers"


def _alphabet(types) -> list[str]:
    return sorted({c for w in types for c in w})


def fit_morph_bpe(types, budget: int = 1024) -> dict:
    morf = load_payload(RES / "e28_tokenizers" / "morfessor.json")

    def barrier(word: str):
        return viterbi(word, morf["logp"])

    t0 = time.time()
    pieces, n_merges = T.learn_bpe_fixed(types, budget, _alphabet(types),
                                         barrier_fn=barrier)
    pieces = list(pieces)
    assert len(pieces) == budget and len(set(pieces)) == budget, len(pieces)
    print(f"  morph_bpe: {len(pieces)} pieces, {n_merges} merges, "
          f"{time.time() - t0:.0f}s", flush=True)
    return {"kind": "morph_bpe", "pieces": pieces, "merges": n_merges,
            "barrier": "morfessor.json via viterbi", "budget": budget}


def fit_samds_ablation(ablate: str, typed) -> dict:
    t0 = time.time()
    payload = SAMDS.fit(typed, ablate=ablate)
    assert len(payload["pieces"]) == 1024, len(payload["pieces"])
    payload["ablate"] = ablate
    print(f"  {ablate}: {len(payload['pieces'])} pieces, "
          f"{time.time() - t0:.0f}s", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--budget", type=int, default=1024)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    types = T.types_from_text()
    print(f"{len(types)} types, alphabet {len(_alphabet(types))}", flush=True)

    if args.verify:
        typed = SAMDS.read_types(DATA / "lm_train.jsonl")
        fresh = SAMDS.fit(typed, ablate="none")
        frozen = json.loads((RES / "e30_tokenizers" / "samds.json")
                            .read_text(encoding="utf-8"))
        same = set(fresh["pieces"]) == set(frozen["pieces"])
        print(f"samds none reproduces the frozen payload: {same} "
              f"({len(fresh['pieces'])} vs {len(frozen['pieces'])} pieces)")
        return 0 if same else 1

    if not args.fit:
        raise SystemExit("pass --fit or --verify")

    jobs = [("morph_bpe", lambda: fit_morph_bpe(types, args.budget))]
    typed = SAMDS.read_types(DATA / "lm_train.jsonl")
    for ablate in ("slot", "mdl"):
        jobs.append((f"samds_no_{ablate}",
                     lambda a=ablate: fit_samds_ablation(a, typed)))

    for name, fn in jobs:
        path = OUT / f"{name}.json"
        if path.exists():
            print(f"{name}: exists, skipping", flush=True)
            continue
        print(f"fitting {name}", flush=True)
        payload = fn()
        path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
