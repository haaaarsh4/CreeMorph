from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e38_lib as E  # noqa: E402
import e38_segmenter as S  # noqa: E402


def test_boundaries_offsets():
    assert E.boundaries(["ki", "maskisin"]) == [2]
    assert E.boundaries(["ni", "t", "astotin"]) == [2, 3]
    assert E.boundaries(["atim"]) == []


def test_f1_extremes():
    assert E.f1(3, 0, 0) == 1.0
    assert E.f1(0, 3, 0) == 0.0
    assert E.f1(0, 0, 3) == 0.0


def test_norm_collapses_orthographies():
    assert E.norm("amātwāwi") == "amâtwâwi"
    assert len(E.norm("amātwāwi")) == len("amâtwâwi")


def test_score_counts_are_consistent():
    gold = {"a": ["a", "b"], "b": ["ab"]}
    pred = {"a": ["a", "b"], "b": ["a", "b"]}
    s = E.score(pred, ["a", "b"], gold, boot=False)
    assert s["tp"] == 1 and s["fp"] == 1 and s["fn"] == 0
    assert 0.0 < s["f1"] < 1.0


def test_segmenter_covers_and_orders_zones():
    pre = {"ni": 0.0, "ki": 0.0}
    stem = {"maskisin": 0.0, "astotin": 0.0, "a": 5.0}
    suf = {"w": 0.0, "ak": 0.0}
    endings = {"nimaskisin": {"w", "ak"}}
    stems = {"w": {"nimaskisin"}, "ak": {"nimaskisin"}}
    parts = S.segment("nimaskisinw", pre, stem, suf, endings, stems)
    assert "".join(parts) == "nimaskisinw"
    assert len(parts) >= 2


def test_segmenter_falls_back_to_characters():
    parts = S.segment("zzz", {}, {}, {}, {}, {})
    assert "".join(parts) == "zzz"


def test_allomorph_merge_needs_both_forms():
    merged = S.merge_allomorphs({"maskisin": 10, "maskisint": 4, "rare": 1, "raret": 1})
    assert merged["maskisin"] == 14
    assert "maskisint" not in merged
    assert "rare" in merged and "raret" in merged  # below the threshold


def test_holm_is_monotone_and_bounded():
    sys.path.insert(0, str(ROOT / "code"))
    import e38_eval as V
    out = V.holm([0.001, 0.02, 0.04, 0.5], 4)
    assert all(0 <= v <= 1 for v in out)
    assert out[0] <= out[1] <= out[2] <= out[3]
    assert out[0] == pytest.approx(0.004)


def test_paired_bootstrap_favours_the_better_arm():
    import e38_eval as V
    gold = {f"w{i}": ["w", "x" * i] for i in range(20)}
    good = {w: ["w", "x" * i] for i, w in enumerate(gold)}
    bad = {w: ["w", "x", "x" * (i - 1)] if i > 1 else ["w", "x"] for i, w in enumerate(gold)}
    r = V.paired(good, bad, sorted(gold), gold, np.random.default_rng(1))
    assert r["delta"] > 0
    assert r["ci95"][0] > 0
