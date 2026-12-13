from __future__ import annotations

import copy
import json
import math
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e31_lib as L  # noqa: E402
import e32_lib as E  # noqa: E402
import e34_lib as U  # noqa: E402
import e35_lib as G  # noqa: E402
import e35_program as P  # noqa: E402
import e35_report as R  # noqa: E402
import e35_neural as N  # noqa: E402


def test_freeze_gate_passes():
    rows = P.verify_freeze(need_map=True)
    for rel in P.REQUIRED + (P.MAP_REL,):
        assert rel in rows
        assert rows[rel]["bytes"] == (ROOT / rel).stat().st_size


def test_frozen_copy_is_read_only_and_identical():
    copy = ROOT / "docs" / "frozen" / "PREREGISTRATION_E35.md"
    assert copy.exists()
    assert copy.stat().st_mode & 0o222 == 0
    assert copy.read_bytes() == (ROOT / "docs" / "PREREGISTRATION_E35.md").read_bytes()


def test_tampered_preregistration_is_refused(tmp_path):
    for rel in ("docs", "results/e35_maps"):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "E35_FREEZE_LOG.md").write_text(
        (ROOT / "docs" / "E35_FREEZE_LOG.md").read_text(), encoding="utf-8")
    (tmp_path / "docs" / "PREREGISTRATION_E35.md").write_text(
        "tampered\n", encoding="utf-8")
    with pytest.raises(P.FreezeError):
        P.verify_freeze(tmp_path)


def test_tampered_map_is_refused(tmp_path):
    for rel in ("docs", "results/e35_maps"):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "E35_FREEZE_LOG.md").write_text(
        (ROOT / "docs" / "E35_FREEZE_LOG.md").read_text(), encoding="utf-8")
    (tmp_path / "docs" / "PREREGISTRATION_E35.md").write_bytes(
        (ROOT / "docs" / "PREREGISTRATION_E35.md").read_bytes())
    src = ROOT / "results" / "e35_maps" / "misaligned.json"
    (tmp_path / "results/e35_maps/misaligned.json").write_text(
        src.read_text()[:100], encoding="utf-8")
    with pytest.raises(P.FreezeError):
        P.verify_freeze(tmp_path, need_map=True)


def test_grid_is_the_registered_plan():
    jobs = P.jobs()
    assert len(jobs) == 140
    counts = Counter(j["arm"] for j in jobs)
    assert counts == {"bpe": 20, "bpe_morphpos": 30,
                      "bpe_morphpos_misaligned": 30,
                      "bpe_morphpos_capacity": 30, "bpe_own": 30}
    assert P.seeds_for("bpe") == tuple(range(20))
    for arm in P.CONFIRM_ORDER:
        assert P.seeds_for(arm) == tuple(range(30))
    tags = [P.tag(j) for j in jobs]
    assert len(tags) == len(set(tags)) == 140
    for j in jobs:
        assert G.ALL_ARMS[j["arm"]]["feature"] in G.FEATURES
    primary = [j for j in jobs if j["seed"] < 20 and j["arm"] in P.ARM_ORDER]
    assert len(primary) == 80


def test_amendment_2_is_frozen_and_registers_the_new_arms():
    rows = P.verify_freeze(need_map=True)
    rel = "docs/E35_AMENDMENT_2.md"
    assert rel in rows and rows[rel]["bytes"] == (ROOT / rel).stat().st_size
    text = (ROOT / rel).read_text(encoding="utf-8")
    for needle in ("bpe_own", "seeds 20–29", "m = 5", "0.060", "0.03"):
        assert needle in text, needle
    assert len(text.splitlines()) <= 40


def test_bpe_own_is_the_dev_argmin_of_the_stored_bpe_probe():
    cfg = G.arm_config("bpe_own")
    doc = json.loads((ROOT / "results" / "e34_tuning.json").read_text())
    rows = [r for r in doc["table"] if r["arm"] == "bpe"]
    best = min(rows, key=lambda r: r["dev_bpc"])
    shared = [r for r in rows
              if all(r[k] == v for k, v in G.SHARED_CONFIG.items())]
    assert len(shared) == 1
    assert cfg == {k: best[k] for k in cfg}
    assert cfg != G.shared_config()
    # the whole point: bpe's own best is better on dev than the shared config
    assert best["dev_bpc"] < shared[0]["dev_bpc"]
    assert G.arm_config("bpe_morphpos") == G.shared_config()


def test_unregistered_arm_or_seed_is_refused(tmp_path):
    d = tmp_path / "results" / "e35_run"
    d.mkdir(parents=True)
    (d / "bpe_own_s29_grid_ep8.json").write_text("{}")
    P.audit_seeds(tmp_path)
    for bad in ("bpe_s20_grid_ep8.json", "bpe_own_s30_grid_ep8.json",
                "nope_s0_grid_ep8.json"):
        (d / bad).write_text("{}")
        with pytest.raises(SystemExit):
            P.audit_seeds(tmp_path)
        (d / bad).unlink()


def _write_bpc(d, arm, seed, bpc):
    (d / f"{arm}_s{seed}_grid_ep8.json").write_text(
        json.dumps({"arm": arm, "seed": seed, "c1_doc_bpc": bpc}))


def test_stopping_rule_is_computed_from_stored_runs(tmp_path):
    d = tmp_path / "results" / "e35_run"
    d.mkdir(parents=True)
    for i, s in enumerate(range(20, 25)):
        base = 2.6
        _write_bpc(d, "bpe_morphpos", s, base + (0.4 if i % 2 else 0.0))
        _write_bpc(d, "bpe_morphpos_misaligned", s, base)
        _write_bpc(d, "bpe_morphpos_capacity", s, base + 0.1)
        _write_bpc(d, "bpe_own", s, base + 0.2)
    st = P.stopping_status(tmp_path, "confirm")
    assert st["evaluated"] is True
    assert st["triggered"] is True
    assert st["sd"]["C1"] > P.STOP_THRESHOLD
    empty = P.stopping_status(tmp_path / "nothing", "confirm")
    assert empty["evaluated"] is False and empty["triggered"] is False


def test_stopping_rule_stops_the_driver_before_launch(tmp_path, monkeypatch):
    import argparse
    d = tmp_path / "results" / "e35_run"
    d.mkdir(parents=True)
    for i, s in enumerate(range(20, 25)):
        base = 2.6
        _write_bpc(d, "bpe_morphpos", s, base + (0.4 if i % 2 else 0.0))
        _write_bpc(d, "bpe_morphpos_misaligned", s, base)
        _write_bpc(d, "bpe_morphpos_capacity", s, base + 0.1)
        _write_bpc(d, "bpe_own", s, base + 0.2)

    launched = []
    monkeypatch.setattr(P, "run_one",
                        lambda *a, **k: launched.append(a) or {})

    class NoSlots:
        def __init__(self, *a, **k):
            pass

        def acquire(self):
            return 0

        def release(self, gpu):
            pass

    monkeypatch.setattr(P, "Slots", NoSlots)
    monkeypatch.setattr(P, "STATUS", tmp_path / "status.json")
    args = argparse.Namespace(slots=1, gpus="0", max_per_gpu=1,
                              min_free_mib=1, gpu_wait=1)
    job = {"arm": "bpe_morphpos", "seed": 25, "phase": "run"}
    assert P.execute([job], args, base=tmp_path) == 0
    assert launched == []
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["stopped"] is True and status["cohort"] == "confirm"


def test_no_stop_when_sds_are_small(tmp_path):
    d = tmp_path / "results" / "e35_run"
    d.mkdir(parents=True)
    for i, s in enumerate(range(20, 25)):
        _write_bpc(d, "bpe_morphpos", s, 2.50 + 0.001 * i)
        _write_bpc(d, "bpe_morphpos_misaligned", s, 2.60 + 0.001 * i)
        _write_bpc(d, "bpe_morphpos_capacity", s, 2.62 + 0.001 * i)
        _write_bpc(d, "bpe_own", s, 2.58 + 0.001 * i)
    st = P.stopping_status(tmp_path, "confirm")
    assert st["evaluated"] is True and st["triggered"] is False


def test_every_arm_flag_is_read_by_the_runner():
    choices = N.parser()._option_string_actions["--feature"].choices
    assert set(choices) == set(G.FEATURES)
    for arm, spec in G.ALL_ARMS.items():
        assert spec["feature"] in choices, arm
    # The driver must pass the registry value, not a default.
    job = {"arm": "bpe_morphpos_misaligned", "seed": 0, "phase": "run"}
    cmd = P.command_for(job, ROOT / "results" / "e35_smoke",
                        G.SHARED_CONFIG)
    i = cmd.index("--feature")
    assert cmd[i + 1] == "misaligned"
    for arm in P.ARM_ORDER + (P.OWN_ARM,):
        cmd = P.command_for({"arm": arm, "seed": 0}, ROOT / "x",
                            G.arm_config(arm))
        i = cmd.index("--feature")
        assert cmd[i + 1] == G.ALL_ARMS[arm]["feature"]


def test_runner_refuses_a_feature_that_is_not_the_arms():
    cmd = [sys.executable, str(ROOT / "code" / "e35_neural.py"), "--arm", "bpe",
           "--feature", "real", "--seed", "0", "--no-items", "--no-kn",
           "--epochs", "1", "--max-sents", "5",
           "--out-dir", str(ROOT / "results" / "e35_smoke" / "tmp")]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode != 0
    assert "registered with feature" in (out.stdout + out.stderr)


def test_shared_config_is_e34s_tuned_bpe_morphpos():
    cfg = G.shared_config()
    table = json.loads((ROOT / "results" / "e34_tuning.json").read_text())
    assert cfg == {k: table["configs"]["bpe_morphpos"][k]
                   for k in G.SHARED_CONFIG}
    assert cfg["depth"] == 6 and cfg["dropout"] == 0.2
    assert table["configs"]["bpe"]["depth"] == 4
    assert table["configs"]["bpe"]["dropout"] == 0.1
    assert cfg != {k: table["configs"]["bpe"][k] for k in G.SHARED_CONFIG}


def test_registered_runs_reject_epochs_or_cap():
    argv = [sys.executable, str(ROOT / "code" / "e35_program.py"), "--phase",
            "all", "--epochs", "2"]
    out = subprocess.run(argv, capture_output=True, text=True)
    assert out.returncode == 2
    assert "8 epochs" in out.stdout


def test_real_feature_is_bit_identical_to_e32():
    sents = L.streams()["grid"][:200]
    tok = G.tokenizer("real", rng=random.Random(0))
    base = E.Tok("bpe_morphpos", rng=random.Random(0))
    for words in sents:
        a = tok.encode_full(words)
        b = base.encode_full(words)
        assert a == b


def test_misalignment_preserves_the_sequence_multiset_per_bucket():
    mp = G.load_map()
    tok = E.Tok("bpe_morphpos", rng=random.Random(0))
    assert mp.payload["slot_derangement_violations"] == 0
    for n, b in mp.buckets.items():
        real = Counter(tuple(tok.side(w, tok.pieces(w))[0])
                       for w in b["members"])
        got = Counter(tuple(s) for s in b["seqs"])
        assert real == got, n
        for s in b["seqs"]:
            assert len(s) == int(n)
        if len(b["members"]) >= 2:
            assert len(set(tuple(s) for s in b["seqs"])) >= 1


def test_misaligned_is_not_a_relabeling():
    sents = L.streams()["grid"][:2000]
    tok = E.Tok("bpe_morphpos", rng=random.Random(0))
    mp = G.load_map()
    pairs, cx, cy = Counter(), Counter(), Counter()
    differ = total = 0
    for words in sents:
        for w in words:
            ps = tok.pieces(w)
            real = tok.side(w, ps)[0]
            mis, _how = mp.sequence(w, len(ps))
            for a, b in zip(real, mis):
                pairs[(a, b)] += 1
                cx[a] += 1
                cy[b] += 1
                differ += int(a != b)
                total += 1
    h_real = -sum(c / total * math.log2(c / total) for c in cx.values())
    mi = sum(c / total * math.log2(c * total / (cx[a] * cy[b]))
             for (a, b), c in pairs.items())
    assert mi < 0.25 * h_real, (mi, h_real)
    assert differ / total >= 0.5, differ / total
    print(f"\n  sample: H(real) {h_real:.6f}  MI {mi:.6f}  "
          f"MI/H {mi / h_real:.4f}  differ {differ / total:.4f}")


def test_misaligned_is_deterministic_and_covers_every_test_type():
    a, b = G.load_map(), G.load_map()
    assert a.payload["self_sha256_of_payload"] == b.payload[
        "self_sha256_of_payload"]
    tok = E.Tok("bpe_morphpos", rng=random.Random(0))
    split = L.build_docsplit()
    for d in split["test"][:120]:
        for w in d["words"]:
            n = len(tok.pieces(w))
            s1, h1 = a.sequence(w, n)
            s2, h2 = b.sequence(w, n)
            assert s1 == s2 and h1 == h2 and len(s1) == n
    cov = a.coverage(tok, [d["words"] for d in split["test"]])
    assert cov["kinds"].get("no-bucket-fallback", 0) == 0
    assert sum(cov["kinds"].values()) == cov["tokens"] == 18951


def test_two_constructions_agree_elementwise():
    sents = L.streams()["grid"][:50]
    t1 = G.tokenizer("misaligned", mmap=G.load_map())
    t2 = G.tokenizer("misaligned", mmap=G.load_map())
    for words in sents:
        assert t1.encode_full(words) == t2.encode_full(words)


def test_capacity_matches_the_marginal_and_is_stable():
    mp = G.load_map()
    words = sorted({w for s in L.streams()["grid"][:400] for w in s})
    tok = E.Tok("bpe_morphpos", rng=random.Random(0))
    vals = []
    for w in words:
        for i in range(len(tok.pieces(w))):
            v = G.capacity_class(w, i, mp.marginal)
            assert 0 <= v < G.N_POS
            assert v == G.capacity_class(w, i, mp.marginal)
            vals.append(v)
    got = Counter(vals)
    mu = mp.marginal
    total = sum(mu)
    tvd = 0.5 * sum(abs(got[v] / len(vals) - mu[v] / total)
                    for v in range(G.N_POS))
    assert tvd < 0.05, tvd


def test_capacity_differs_from_real_at_a_high_rate():
    sents = L.streams()["grid"][:200]
    real = G.tokenizer("real")
    cap = G.tokenizer("capacity", mmap=G.load_map())
    differ = total = 0
    for words in sents:
        _i, _c, pr, _a = real.encode_full(words)
        _i, _c, pc, _a = cap.encode_full(words)
        for a, b in zip(pr, pc):
            if a == G.SPECIAL_POS:
                continue
            differ += int(a != b)
            total += 1
    assert differ / total >= 0.5, differ / total


def test_fingerprint_separates_the_three_features():
    sents = L.streams()["grid"][:100]
    fps = {}
    for feature in ("none", "real", "misaligned", "capacity"):
        tok = G.tokenizer(feature, mmap=G.load_map())
        fps[feature] = G.fingerprint([tok.encode_full(w)[2] for w in sents])
    assert fps["real"]["sha256"] != fps["misaligned"]["sha256"]
    assert fps["real"]["sha256"] != fps["capacity"]["sha256"]
    assert fps["real"]["sha256"] != fps["none"]["sha256"]
    again = G.tokenizer("real")
    assert G.fingerprint([again.encode_full(w)[2] for w in sents])[
        "sha256"] == fps["real"]["sha256"]
    assert fps["real"]["positions"] > 0
    assert sum(fps["real"]["counts"]) == fps["real"]["positions"]


def _fake(parent_sha: str, control_sha: str) -> tuple[dict, dict]:
    parent = {"arm": "bpe_morphpos", "seed": 0,
              "class_stream_sha256": parent_sha,
              "scored_stream_sha256": parent_sha}
    control = {"arm": "bpe_morphpos_misaligned", "seed": 0,
               "class_stream_sha256": control_sha,
               "scored_stream_sha256": control_sha}
    return control, parent


def test_report_refuses_identical_fingerprint():
    control, parent = _fake("a" * 64, "a" * 64)
    with pytest.raises(R.Refusal) as exc:
        R.check_pair(control, parent)
    assert "same class_stream_sha256" in str(exc.value)
    control, parent = _fake("a" * 64, "b" * 64)
    R.check_pair(control, parent)                  # different streams: allowed
    control["scored_stream_sha256"] = parent["scored_stream_sha256"]
    with pytest.raises(R.Refusal) as exc:
        R.check_pair(control, parent)
    assert "same scored_stream_sha256" in str(exc.value)


def test_report_refuses_a_missing_fingerprint():
    control, parent = _fake("a" * 64, "b" * 64)
    del control["class_stream_sha256"]
    with pytest.raises(R.Refusal) as exc:
        R.check_pair(control, parent)
    assert "missing class_stream_sha256" in str(exc.value)


def test_finished_requires_both_fingerprints(tmp_path):
    job = {"arm": "bpe_morphpos", "seed": 0, "phase": "run"}
    d = tmp_path / "results" / "e35_run"
    d.mkdir(parents=True)
    p = d / "bpe_morphpos_s0_grid_ep8.json"
    rec = {"arm": "bpe_morphpos", "seed": 0, "epochs": 8, "c1_doc_bpc": 2.7,
           "feature": "real", "config": G.shared_config()}
    p.write_text(json.dumps(rec))
    assert P.finished(job, tmp_path) is False
    rec["class_stream_sha256"] = "a" * 64
    p.write_text(json.dumps(rec))
    assert P.finished(job, tmp_path) is False
    rec["scored_stream_sha256"] = "b" * 64
    p.write_text(json.dumps(rec))
    assert P.finished(job, tmp_path) is True
    rec["status"] = "partial"
    p.write_text(json.dumps(rec))
    assert P.finished(job, tmp_path) is False


def test_smoke_and_repro_cannot_write_the_registered_directory():
    with pytest.raises(SystemExit):
        P._guard(P.RUNS, "--smoke")
    with pytest.raises(SystemExit):
        P._guard(P.RUNS, "--repro-e34")


def test_training_loop_matches_e34():
    import torch
    import e34_neural as N34

    # Identical CPU runs need a fixed reduction order to match bit for bit.
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        sents = L.streams()["grid"][:40]
        tok = G.tokenizer("real")
        wins = E.windows_for(tok, sents)
        cfg = {"width": 8, "depth": 1, "dropout": 0.0, "weight_decay": 0.01,
               "label_smoothing": 0.0, "schedule": "constant"}
        m1 = G.build_model(cfg, 0, len(tok.vocab), side=True)
        state = copy.deepcopy(m1.state_dict())
        a = N34.train(m1, tok, wins, 2, "cpu", dev_wins=None, log=False)
        m2 = G.build_model(cfg, 0, len(tok.vocab), side=True)
        m2.load_state_dict(state)
        b = N.train(m2, tok, wins, 2, "cpu", dev_wins=None, log=False)
        for k in ("first_loss", "last_loss", "epochs", "epochs_run"):
            assert a[k] == b[k], (k, a[k], b[k])
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1, p2)
    finally:
        torch.set_num_threads(prev)


def test_kn_path_accepts_the_e35_tokenizer():
    tok = G.tokenizer("real")
    base = E.Tok("bpe_morphpos")
    sents = L.streams()["grid"][:25]
    for w in sents:
        assert tok.encode(w) == base.encode(w)
        assert tok.encode_word_seq(w) == base.encode_word_seq(w)
        assert tok.encode_word(w[0]) == base.encode_word(w[0])
    lm = N.kn_fit(tok, sents)
    arr = N.kn_arrays(tok, lm, sents[0])
    assert len(arr) == len(tok.encode_word_seq(sents[0])[0]) + 1
    assert all(math.isfinite(x) for x in arr)


def _fake_grid(tmp_path, identical_control: bool = False) -> Path:
    runs = tmp_path / "e35_run"
    runs.mkdir()
    docs = [{"doc_id": f"d{i}", "nll": 100.0 + i, "chars": 50} for i in range(4)]
    items = {str(i): {"stem": "s", "ending": "e",
                      "candidates": {"e": 1.0 + i, "x": 2.0 + i},
                      "argmin": "e", "exact": 1} for i in range(3)}
    offsets = {"bpe": 0.30, "bpe_morphpos": 0.0,
               "bpe_morphpos_misaligned": 0.10, "bpe_morphpos_capacity": 0.20}
    for arm, off in offsets.items():
        for seed in range(20):
            jitter = 0.01 * ((seed * 7 + len(arm)) % 5)   # sd > 0, per-arm
            rec = {"arm": arm, "seed": seed,
                   "c1_doc_bpc": 2.0 + off + jitter,
                   "doc_items": [dict(d) for d in docs],
                   "items": copy.deepcopy(items), "items_exact": 0.5,
                   "items_scored": 300, "runner_sha256": "r" * 64,
                   "config": {"width": 128},
                   "class_stream_sha256": f"{arm}-{seed}-c",
                   "scored_stream_sha256": f"{arm}-{seed}-s"}
            if identical_control and arm == "bpe_morphpos_misaligned":
                rec["class_stream_sha256"] = f"bpe_morphpos-{seed}-c"
            (runs / f"{arm}_s{seed}_grid_ep8.json").write_text(json.dumps(rec))
    return runs


def test_build_writes_the_registered_report(tmp_path, monkeypatch):
    runs = _fake_grid(tmp_path)
    monkeypatch.setattr(R, "RUNS", runs)
    monkeypatch.setattr(R, "OUT_JSON", tmp_path / "e35_report.json")
    monkeypatch.setattr(R, "OUT_MD", tmp_path / "E35_REPORT.md")
    assert R.build() == 0
    rep = json.loads((tmp_path / "e35_report.json").read_text())
    assert rep["floor"] == 0.03 and rep["holm_m"] == 5
    assert rep["sentence"]["P1"]["mean"] == pytest.approx(-0.10, abs=1e-9)
    assert rep["sentence"]["P1"]["p_holm"] < 0.05
    assert rep["sentence"]["P1"]["gain"] is True
    assert rep["outcome"]["key"] == "alignment"
    assert set(rep["sentence"]) == {"P1", "P2", "P3", "P4", "P5"}
    assert rep["items"]["P1"]["bpc"]["items"] == 3
    text = (tmp_path / "E35_REPORT.md").read_text()
    for needle in ("(a) real versus misaligned", "(b) real versus capacity",
                   "(c) real versus BPE", "Deviations",
                   "Nulls and invalid cells (equal prominence)"):
        assert needle in text


def test_build_refuses_identical_control_fingerprint(tmp_path, monkeypatch):
    runs = _fake_grid(tmp_path, identical_control=True)
    monkeypatch.setattr(R, "RUNS", runs)
    monkeypatch.setattr(R, "OUT_JSON", tmp_path / "e35_report.json")
    monkeypatch.setattr(R, "OUT_MD", tmp_path / "E35_REPORT.md")
    assert R.build() == 2
    assert not (tmp_path / "e35_report.json").exists()
    assert not (tmp_path / "E35_REPORT.md").exists()


def _fake_amendment_grid(tmp_path) -> Path:
    import e35_addendum as AD  # noqa: F401  (import check)
    runs = tmp_path / "e35_run"
    runs.mkdir()
    items = {str(i): {"stem": "s", "ending": "e",
                      "candidates": {"e": 1.0 + i, "x": 2.0 + i},
                      "argmin": "e", "exact": 1} for i in range(3)}
    offsets = {"bpe": 0.30, "bpe_own": 0.25, "bpe_morphpos": 0.0,
               "bpe_morphpos_misaligned": 0.10, "bpe_morphpos_capacity": 0.20}
    for arm, off in offsets.items():
        # The documents' NLL follows the arm's level, so the comparison has a direction.
        docs = [{"doc_id": f"d{i}", "nll": (2.0 + off) * 50 + i,
                 "chars": 50} for i in range(8)]
        seeds = range(20) if arm == "bpe" else range(30)
        cfg = G.arm_config(arm)
        for seed in seeds:
            jitter = 0.01 * ((seed * 7 + len(arm)) % 5)
            rec = {"arm": arm, "seed": seed, "epochs": 8,
                   "feature": G.ALL_ARMS[arm]["feature"], "config": cfg,
                   "c1_doc_bpc": 2.0 + off + jitter,
                   "doc_items": [dict(d) for d in docs],
                   "items": copy.deepcopy(items), "items_exact": 0.5,
                   "items_scored": 300, "runner_sha256": "r" * 64,
                   "class_stream_sha256": f"{arm}-{seed}-c",
                   "scored_stream_sha256": f"{arm}-{seed}-s"}
            (runs / f"{arm}_s{seed}_grid_ep8.json").write_text(json.dumps(rec))
    return runs


def test_addendum_builds_three_blocks(tmp_path, monkeypatch):
    import e35_addendum as AD
    monkeypatch.setattr(AD, "RUNS", _fake_amendment_grid(tmp_path))
    assert AD.missing_runs() == []
    p = AD.build_payload()
    assert p["dev_probe"]["shared_idx"] == 7
    assert p["dev_probe"]["best_bpe_idx"] == 6
    assert p["dev_probe"]["own_is_best_bpe"] is True
    assert p["sentence"]["seeds_0_19"]["Q4"]["n"] == 20
    assert p["sentence"]["seeds_20_29"]["C1"]["n"] == 10
    assert p["sentence"]["pooled"]["C1"]["n"] == 30
    assert set(p["sentence"]["seeds_20_29"]) == {"C1", "C2", "C3", "C4", "C5"}
    assert p["robustness"]["docs"] == 8
    assert sum(r["docs_won"] for r in p["robustness"]["rows"].values()) > 0
    text = AD.render(p)
    for needle in ("Step 1", "Step 2", "Pooled seeds 0–29", "300 frozen items",
                   "Deviations in this addendum", "bpe_own"):
        assert needle in text, needle


def test_addendum_refuses_incomplete_runs(tmp_path, monkeypatch):
    import e35_addendum as AD
    runs = _fake_amendment_grid(tmp_path)
    (runs / "bpe_own_s29_grid_ep8.json").unlink()
    monkeypatch.setattr(AD, "RUNS", runs)
    assert AD.missing_runs() == ["bpe_own_s29"]
    with pytest.raises(AD.Missing):
        AD.build_payload()


def test_addendum_append_replaces_not_duplicates(tmp_path):
    import e35_addendum as AD
    md = tmp_path / "E35_REPORT.md"
    md.write_text("# body\n")
    AD.append(AD.MARKER.strip() + "\n\nfirst\n", md)
    AD.append(AD.MARKER.strip() + "\n\nsecond\n", md)
    text = md.read_text()
    assert text.count("## Addendum") == 1
    assert "second" in text and "first" not in text
    assert text.startswith("# body")
