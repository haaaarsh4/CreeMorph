from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e39_lib as S  # noqa: E402
import e39_program as P  # noqa: E402


def test_arm_registry_and_families():
    assert len(S.ARMS) == 20
    assert set(S.ARMS_ORDER) == set(S.ARMS)
    assert len(P.FAMILIES["char"]) == 5
    assert len(P.FAMILIES["vocab"]) == 4
    assert S.ARMS["bpe_4096"]["char"] is None
    assert S.ARMS["bpe_4096_char"]["char"] == "samds"
    assert S.ARMS["bpe_4096_mis"]["char"] == "misaligned"
    assert S.ARMS["unigram_4096_pm"]["param_match"] == "bpe_4096"


def test_jobs_and_tune_counts():
    assert len(P.main_jobs()) == 200
    assert len(P.tune_jobs()) == 36
    assert {j["seed"] for j in P.main_jobs()} == set(range(10))
    assert set(P.CONFIRM_SEEDS) == set(range(40, 50))


def test_piece_reconstruction_and_channel():
    for arm in ("bpe_4096", "bpe_4096_char", "bpe_4096_mis",
                "morf_uncapped", "unigram_4096"):
        tok = S.Tok39(arm)
        for w in ("nitastotin", "kimaskisina", "tânisi"):
            assert "".join(tok.pieces(w)) == w
            chan = tok.channel(w)
            assert len(chan) == len(tok.pieces(w))
            if tok.source is None:
                assert all(c == ([], [], []) for c in chan)
            else:
                assert sum(len(c) for c, _b, _p in chan) == len(w)
    a = S.Tok39("bpe_4096_char")
    m = S.Tok39("bpe_4096_mis")
    assert a.channel("nitastotin") != m.channel("nitastotin")


def test_plain_channel_is_empty():
    tok = S.Tok39("bpe_8192")
    assert all(c == ([], [], []) for c in tok.channel("nitastotin"))
    rec = S.feature_fingerprint(S.windows39(tok, [["nitastotin"]]))
    assert rec["kind"] == "none"


def test_class_stream_differs_from_plain():
    a = S.class_stream_fingerprint(S.Tok39("bpe_4096_char"),
                                   [["nitastotin"], ["kimaskisina"]])
    b = S.class_stream_fingerprint(S.Tok39("bpe_4096"),
                                   [["nitastotin"], ["kimaskisina"]])
    assert a["sha256"] != b["sha256"]
    assert a["units"] > 0 and b["units"] == 0


def test_parameter_match_is_at_least_target():
    cfg = dict(S.GRID[0])
    v = len(S.Tok39("unigram_4096").vocab)
    target = 100_000
    w = S.match_width(v, cfg, target)
    assert w >= 16
    assert S.params_of(v, dict(cfg, width=w), False) >= target


def test_holm_is_monotone():
    adj = P.holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.5, "e": 0.9})
    vals = [adj[k] for k in ("a", "b", "c", "d", "e")]
    assert all(0 <= x <= 1 for x in vals)
    assert vals == sorted(vals)
    assert vals[0] == pytest.approx(0.005)


def test_stopping_rule_fires_only_after_five_seeds(tmp_path):
    d = tmp_path / "results" / "e39_run"
    d.mkdir(parents=True)
    # All ten arms that make up C1-C5, four seeds first: not evaluated.
    pairs = [(c[1], c[2]) for c in P.CONTRASTS if c[0].startswith("C")]
    for seed in range(4):
        for a, b in pairs:
            for arm, v in ((a, 2.40), (b, 2.50)):
                (d / f"{arm}_s{seed}_grid_ep4.json").write_text(json.dumps(
                    {"arm": arm, "seed": seed, "c1_doc_bpc": v}))
    assert P.stopping_status(tmp_path)["evaluated"] is False
    # A fifth seed with a large alternating difference fires the rule.
    for a, b in pairs:
        for k, (arm, v) in enumerate(((a, 2.40 + 0.4), (b, 2.50 - 0.4))):
            (d / f"{arm}_s4_grid_ep4.json").write_text(json.dumps(
                {"arm": arm, "seed": 4, "c1_doc_bpc": v}))
    st = P.stopping_status(tmp_path)
    assert st["evaluated"] is True
    assert st["triggered"] is True


def test_confirm_is_not_blocked_by_the_main_stopping_rule(tmp_path, monkeypatch):
    import argparse

    class NoSlots:
        def __init__(self, *a, **k):
            pass

        def acquire(self):
            return 0

        def release(self, gpu):
            pass

    monkeypatch.setattr(P, "stopping_status", lambda base: {
        "evaluated": True, "triggered": True, "threshold": 0.060, "sd": {}})
    state = {"done": False}
    monkeypatch.setattr(P, "finished", lambda job, base: state["done"])
    def fake_run(job, gpu, out, cmd, base=None):
        state["done"] = True
        return {"rc": 0, "seconds": 0.1, "gpu": 0, "log": "x.log"}
    monkeypatch.setattr(P, "run_one", fake_run)
    monkeypatch.setattr(P, "Slots", NoSlots)
    monkeypatch.setattr(P, "STATUS", tmp_path / "status.json")
    monkeypatch.setattr(P, "LOGS", tmp_path)
    args = argparse.Namespace(slots=1, gpus="0", max_per_gpu=1,
                              min_free_mib=1, gpu_wait=1)
    assert P.execute([P.main_jobs()[0]], args, base=tmp_path, gate=False) == 0
    assert state["done"] is True


def test_stopping_rule_does_not_fire_on_quiet_runs(tmp_path):
    d = tmp_path / "results" / "e39_run"
    d.mkdir(parents=True)
    pairs = [(c[1], c[2]) for c in P.CONTRASTS if c[0].startswith("C")]
    for seed in range(5):
        for a, b in pairs:
            for arm, v in ((a, 2.40 + 0.001 * seed), (b, 2.45)):
                (d / f"{arm}_s{seed}_grid_ep4.json").write_text(json.dumps(
                    {"arm": arm, "seed": seed, "c1_doc_bpc": v}))
    st = P.stopping_status(tmp_path)
    assert st["evaluated"] is True
    assert st["triggered"] is False
