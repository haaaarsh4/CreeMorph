#!/usr/bin/env python
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
KEY = ROOT / "data" / "human_key" / "cree_splits_v1.csv"


def load_key(path: Path = KEY, dialect: str | None = "Plains Cree") -> list[dict]:
    """Rows of the human key, restricted to one dialect by default."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if dialect is None:
        return rows
    return [r for r in rows if r.get("dialect") == dialect]


def split_parts(split: str) -> tuple[str, str] | None:
    """Split into stem and ending; the ending is the final chunk."""
    if not split or "|" not in split:
        return None
    chunks = split.split("|")
    if len(chunks) < 2 or any(not c for c in chunks):
        return None
    return "".join(chunks[:-1]), chunks[-1]


def pair_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        parts = split_parts(r["split"])
        if parts is None:
            continue
        out.append({"word": r["word"].strip().lower(), "stem": parts[0],
                    "ending": parts[1], "n_chunks": r["split"].count("|") + 1,
                    "source_id": r["source_id"], "split_type": r["split_type"]})
    return out


def _combo(p: dict) -> tuple[str, str]:
    return (p["stem"], p["ending"])


def build_recomb(pairs: list[dict], every: int = 3) -> dict:
    endings_per_stem = collections.Counter(p["stem"] for p in pairs)
    stems_per_ending = collections.Counter(p["ending"] for p in pairs)
    candidates = [p for p in pairs
                  if endings_per_stem[p["stem"]] >= 2
                  and stems_per_ending[p["ending"]] >= 2]
    ordered = sorted(candidates, key=lambda p: (p["ending"], p["stem"]))
    test, seen = [], set()
    for i, p in enumerate(ordered):
        if i % every:
            continue
        if _combo(p) in seen:
            continue
        seen.add(_combo(p))
        test.append(p)
    held = {_combo(p) for p in test}
    train = [p for p in pairs if _combo(p) not in held]
    train_stems = {p["stem"] for p in train}
    train_endings = {p["ending"] for p in train}
    usable = [p for p in test if p["stem"] in train_stems and p["ending"] in train_endings]
    return {"test": usable, "train": train, "held": held,
            "train_stems": train_stems, "train_endings": train_endings,
            "candidates": len(candidates), "held_out": len(test),
            "dropped_unusable": len(test) - len(usable)}


def build_stemhold(pairs: list[dict], every: int = 3) -> dict:
    per_stem = collections.Counter(p["stem"] for p in pairs)
    multi = sorted({p["stem"] for p in pairs if per_stem[p["stem"]] >= 2})
    held_stems = set(multi[::every])
    test = [p for p in pairs if p["stem"] in held_stems]
    train = [p for p in pairs if p["stem"] not in held_stems]
    train_endings = {p["ending"] for p in train}
    usable = [p for p in test if p["ending"] in train_endings]
    return {"test": usable, "train": train, "held_stems": held_stems,
            "train_stems": {p["stem"] for p in train},
            "train_endings": train_endings,
            "dropped_unusable": len(test) - len(usable)}


def check_recomb(res: dict) -> None:
    """Assert the properties Question B needs.  Raises AssertionError."""
    assert res["test"], "recomb test set is empty"
    train_combos = {_combo(p) for p in res["train"]}
    for p in res["test"]:
        assert _combo(p) not in train_combos, f"combination in training: {_combo(p)}"
        assert p["stem"] in res["train_stems"], f"stem unseen: {p['stem']}"
        assert p["ending"] in res["train_endings"], f"ending unseen: {p['ending']}"


def check_stemhold(res: dict) -> None:
    """Assert no held-out stem survives in training.  Raises AssertionError."""
    assert res["test"], "stemhold test set is empty"
    for p in res["test"]:
        assert p["stem"] not in res["train_stems"], f"held-out stem in training: {p['stem']}"
        assert p["ending"] in res["train_endings"], f"ending unseen: {p['ending']}"
