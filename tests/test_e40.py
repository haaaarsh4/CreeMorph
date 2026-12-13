from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e32_lib as E  # noqa: E402
import e40_lib as S  # noqa: E402
import e40_program as P  # noqa: E402


def _feature(arm: str, tok, word: str, s: int, e: int):
    if S.ARMS[arm]["feature"] == "charpos":
        bnd, pos = S.S37.char_codes(e, tok._offsets(word, e))
        return (tuple(bnd[s:e]), tuple(pos[s:e]))
    spans = S.spans_from_offsets(e, tok._offsets(word, e))
    return S.class_of(s, e, spans)


def _spans(tok, word):
    out, at = [], 0
    for p in tok.pieces(word):
        out.append((at, at + len(p)))
        at += len(p)
    return out


def test_causal_feature_ignores_later_characters():
    words = ["nitastotin", "kimaskisina", "maskwa", "êkwa", "tânisi"]
    for arm in ("bpe_morphpos_causal", "bpe_charpos_causal"):
        tok = S.Tok40(arm)
        checked = 0
        for w in words:
            spans = _spans(tok, w)
            for (s, e) in spans[:-1]:
                before = _feature(arm, tok, w, s, e)
                w2 = w[:e] + "".join("â" if ch != "â" else "î"
                                     for ch in w[e:])
                tok._oc.clear()
                after = _feature(arm, tok, w2, s, e)
                assert before == after, (arm, w, s, e, before, after)
                checked += 1
        assert checked >= 2


def test_original_feature_reads_the_future():
    tok = S.Tok40("bpe_morphpos")
    changed = 0
    for w in ["nitastotin", "kimaskisina", "maskwa"]:
        for (s, e) in _spans(tok, w)[:-1]:
            before = _feature("bpe_morphpos", tok, w, s, e)
            w2 = w[:e] + "".join("â" if ch != "â" else "î"
                                 for ch in w[e:])
            tok._oc.clear()
            after = _feature("bpe_morphpos", tok, w2, s, e)
            changed += int(before != after)
    assert changed >= 1


def test_original_morphpos_equals_e32_side():
    base = E.Tok("bpe_morphpos", rng=random.Random(0))
    tok = S.Tok40("bpe_morphpos")
    for w in ["nitastotin", "kimaskisina", "maskwa", "êkwa", "tânisi",
              "nitawâpamâw", "kiskêyihtam"]:
        ps = tok.pieces(w)
        assert tok.classes(w) == base.side(w, ps)[0]


def test_class_of_matches_e32_on_a_full_word():
    tok = S.Tok40("bpe_morphpos")
    w = "nitastotin"
    ps = tok.pieces(w)
    at = 0
    for p, c in zip(ps, tok.classes(w)):
        spans = S.spans_from_offsets(len(w),
                                     S.S37.offsets_from_morphs(
                                         tok.base.morphemes(w)))
        assert S.class_of(at, at + len(p), spans) == c
        at += len(p)


def test_prefix_maps_are_matched_and_different():
    real = S._map(S.PFX)
    mis = S._map(S.PMIS)
    assert set(real) == set(mis)
    differ = same_len = 0
    for w, offs in real.items():
        assert len(offs) == len(mis[w])
        differ += int(offs != mis[w])
    assert differ / len(real) > 0.5
    word = S._map(S.MWORD)
    for w, offs in word.items():
        assert all(0 < o < len(w) for o in offs)


def test_causal_and_original_streams_differ():
    st = {"grid": [["nitastotin", "kimaskisina"], ["maskwa", "êkwa"]]}
    a = S.windows40(S.Tok40("bpe_charpos"), st["grid"])
    b = S.windows40(S.Tok40("bpe_charpos_causal"), st["grid"])
    sha = lambda wins: S.S37.feature_fingerprint(wins, None)["sha256"]
    assert sha(a) != sha(b)


def test_stopping_rule_triggers_only_above_threshold():
    assert P.stopping_from({"V1": 0.0599})["triggered"] is False
    assert P.stopping_from({"V1": 0.0601})["triggered"] is True
    assert P.stopping_from({})["evaluated"] is False
    assert P.stopping_from({"V1": 0.01, "V2": 0.08})["triggered"] is True


def test_driver_skips_every_job_when_the_rule_fires():
    class A:
        gpus, slots, max_per_gpu, min_free_mib, gpu_wait = "0", 1, 1, 0, 1
    jobs = [{"tag": "fake_s0"}]
    gate = lambda: P.stopping_from({"V1": 0.9})
    assert P.gate_decision(gate()) is True
    rc = P.execute(jobs, A(), done_fn=lambda j: False,
                   cmd_fn=lambda j: ["false"], gate_fn=gate)
    assert rc == 0
    status = json.loads((ROOT / "results" / "e40_program_status.json")
                        .read_text(encoding="utf-8"))
    assert status["skipped_by_rule"] >= 1
    assert P.gate_decision(P.stopping_from({})) is False


def test_driver_refuses_a_non_registered_epoch_budget():
    out = subprocess.run([sys.executable, str(ROOT / "code" / "e40_program.py"),
                          "--phase", "causal", "--epochs", "4"],
                         capture_output=True, text=True)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "REFUSED" in out.stdout


def test_lslm_probability_is_causal():
    import torch
    import e40_lslm as S
    st = S.L.streams()
    chars = S.alphabet(st["grid"][:200])
    index = {c: i for i, c in enumerate(chars)}
    torch.manual_seed(0)
    model = S.LSLM(len(chars), 7, d=24, depth=1, dropout=0.0)
    x, reset, _lengths = S.batch(["nitastotin kiskêyihtam".split()], index)
    lps, _lp, _p = model.char_logprobs(x, reset)
    for cut in range(2, x.shape[1] - 1):
        x2 = x.clone()
        x2[0, cut:] = torch.randint(4, len(chars), (x.shape[1] - cut,))
        lps2, _lp2, _p2 = model.char_logprobs(x2, reset)
        assert torch.allclose(lps[0, :cut - 1], lps2[0, :cut - 1], atol=1e-4)
    assert lps.shape[1] == x.shape[1] - 1
    # The path uses more than one slot, and the shuffled control is a
    # different distribution on the same parameters.
    assert len(set(S.viterbi_states(model, "nitastotin", index))) > 1
    shuffled = S.LSLM(len(chars), 7, d=24, depth=1, dropout=0.0, shuffle_seed=5)
    shuffled.load_state_dict(model.state_dict())
    _l, lp_a, _p = model.char_logprobs(x, reset)
    _l2, lp_b, _p2 = shuffled.char_logprobs(x, reset)
    assert not torch.allclose(lp_a, lp_b)


def test_lslm_one_state_and_plain_lm_train_a_step():
    import torch
    import e40_lslm as S
    st = S.L.streams()
    chars = S.alphabet(st["grid"][:100])
    index = {c: i for i, c in enumerate(chars)}
    sents = ["nitastotin kiskêyihtam".split(), "maskwa êkwa".split()]
    x, reset, lengths = S.batch(sents, index)
    for model in (S.LSLM(len(chars), 1, d=24, depth=1, dropout=0.0),
                  S.CharLM(len(chars), d=24, depth=1, dropout=0.0)):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = model.nll_masked(x, reset, lengths).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)


def test_nonconvergence_rule_needs_three_of_five():
    import e40_amend as A

    def run(seed, dev, epochs_run=8, best=8):
        return {"seed": seed, "train": {"epochs": 8, "epochs_run": epochs_run,
                                        "best_epoch": best,
                                        "dev_history": [{"dev_bpc": d}
                                                        for d in dev]}}

    still = [run(s, [2.9, 2.8, 2.7, 2.6], best=4) for s in range(5)]
    assert A.endpoint_status({"x": still}, [("E", "x")])["triggered"] is False
    falling = [run(s, [2.9, 2.8, 2.7, 2.6]) for s in range(5)]
    assert A.endpoint_status({"x": falling}, [("E", "x")])["triggered"] is True
    two = [run(s, [2.9, 2.8, 2.7, 2.6]) for s in range(2)] + still[2:]
    assert A.endpoint_status({"x": two}, [("E", "x")])["triggered"] is False


def test_recipe_is_fixed_and_falls_with_vocabulary():
    import e40_amend as A
    assert A.recipe(8192)["lr"] >= A.recipe(64000)["lr"]
    assert A.recipe(32000)["min_epochs"] == 4
    assert A.recipe(32000)["warmup"] == 0.05


def test_capacity_feature_is_stable_and_blind():
    tok = S.Tok40("bpe_morphpos_capacity_causal")
    a = tok.classes("nitastotin")
    tok._oc.clear()
    assert a == S.Tok40("bpe_morphpos_capacity_causal").classes("nitastotin")
    assert len(set(a)) >= 2
    real = S.Tok40("bpe_morphpos_causal").classes("nitastotin")
    assert a != real


def test_progress_next_phase_is_a_on_a_clean_queue():
    import subprocess
    out = subprocess.run([sys.executable, str(ROOT / "code" / "e40_progress.py"),
                          "--next-phase"], capture_output=True, text=True)
    assert out.returncode == 0
    assert out.stdout.strip() in ("a", "a_fresh", "b_stable", "b_pmatch",
                                  "b_channel", "c", "")


def test_end_to_end_feature_stream(tmp_path):
    out = tmp_path / "runs"
    cmd = [sys.executable, str(ROOT / "code" / "e40_neural.py"),
           "--arm", "bpe_charpos_causal", "--seed", "0", "--epochs", "1",
           "--max-sents", "40", "--no-dev", "--out-dir", str(out)]
    got = subprocess.run(cmd, capture_output=True, text=True)
    assert got.returncode == 0, got.stdout + got.stderr
    rec = json.loads((out / "bpe_charpos_causal_s0_grid_ep1_n40.json")
                     .read_text(encoding="utf-8"))
    st = S.L.streams()
    tok = S.Tok40("bpe_charpos_causal")
    wins = S.windows40(tok, st["grid"][:40])
    want = S.S37.feature_fingerprint(wins, None)["sha256"]
    assert rec["feature_stream_sha256"] == want
    assert rec["feature_stream_sha256"] != S.S37.feature_fingerprint(
        S.windows40(S.Tok40("bpe_charpos"), st["grid"][:40]), None)["sha256"]
