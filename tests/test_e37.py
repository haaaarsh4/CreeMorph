from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e32_lib as E  # noqa: E402
import e35_lib as G  # noqa: E402
import e37_lib as S  # noqa: E402
import e37_neural as N  # noqa: E402
import e37_program as P  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return E.Tok("bpe_morphpos", rng=random.Random(0))


def test_arm_registry():
    assert len(S.ARMS) == 6
    assert set(S.ARMS_ORDER) == set(S.ARMS)
    assert S.CHAR_ARMS == ("bpe_charpos", "bpe_charpos_knanchor",
                           "bpe_charpos_misaligned", "bpe_charpos_capacity",
                           "bpe_charpos_knanchor_fst")
    assert set(S.KN_ARMS) == {"bpe_knanchor", "bpe_charpos_knanchor",
                              "bpe_charpos_knanchor_fst"}
    assert S.ARMS["bpe_charpos"]["kn"] is False
    assert S.ARMS["bpe_knanchor"]["char"] is False
    assert S.ARMS["bpe_charpos_knanchor_fst"]["source"] == "fst"


def test_shared_config_is_e35s():
    assert S.shared_config() == G.SHARED_CONFIG
    assert S.arm_config("bpe_charpos") == G.SHARED_CONFIG
    with pytest.raises(SystemExit):
        S.arm_config("not_an_arm")


def test_char_codes_place_boundaries(tok):
    for w in ("nitastotin", "kimaskisina", "nimosôm", "tânisi"):
        offs = S.offsets_from_morphs(tok.morphemes(w))
        bnd, pos = S.char_codes(len(w), offs)
        assert len(bnd) == len(w) == len(pos)
        assert sum(bnd) == len(offs)
        assert set(bnd) <= {0, 1}
        assert all(0 <= p < S.N_CHARPOS for p in pos)
        for o in offs:
            assert bnd[o] == 1
        assert bnd[0] == 0
        # A character at the start of a morpheme has edge code 0 on the left.
        for o in [0] + sorted(offs):
            assert pos[o] % 4 == 0


def test_channel_covers_every_piece(tok):
    for arm in S.CHAR_ARMS:
        t = S.Tok37(arm)
        for w in ("nitastotin", "kimaskisina", "tânisi"):
            ps = t.pieces(w)
            ch = t.channel(w)
            assert len(ch) == len(ps)
            assert sum(len(c) for c, _b, _p in ch) == len(w)
            assert all(len(c) == len(b) == len(p) for c, b, p in ch)
        ids, chars, _pos, _aux, chan = t.encode_full(["nitastotin"])
        assert len(ids) == len(chan) == len(chars)
    b = S.Tok37("bpe_knanchor")
    assert all(c == ([], [], []) for c in b.channel("nitastotin"))


def test_control_streams_differ(tok):
    words = ["nitastotin", "kimaskisina", "nimosôm", "tânisi", "maskwa"]
    sinks = {}
    for arm in ("bpe_charpos", "bpe_charpos_misaligned",
                "bpe_charpos_capacity", "bpe_charpos_knanchor_fst"):
        t = S.Tok37(arm)
        sinks[arm] = json.dumps([c for w in words for c in t.channel(w)])
    assert len(set(sinks.values())) == len(sinks), "two character arms match"
    # A and A+B share the channel by design; only the prior differs.
    a = S.Tok37("bpe_charpos")
    ab = S.Tok37("bpe_charpos_knanchor")
    assert a.channel("nitastotin") == ab.channel("nitastotin")


def test_maps_cover_the_types(tok):
    mis = S.load_char_map(S.MISALIGNED)
    fst = S.load_char_map(S.FST_MAP)
    for w in ("nitastotin", "kimaskisina", "tânisi"):
        assert isinstance(mis.offsets(w), set)
        assert isinstance(fst.offsets(w), set)
    assert fst.payload["how"]["fst"] > 20_000
    assert mis.payload["types"] == fst.payload["types"] >= 190_000


def test_crossfit_prior_excludes_its_own_sentence():
    from e32_neural import kn_arrays, kn_view
    st = S.L.streams()
    s0 = st["grid"][0]
    s1 = st["grid"][1]
    base, _ = S.crossfit_prior([s0, s1], folds=2, log=lambda *a: None)
    manual = kn_view(S.prior_model([s1]), S.KN_ORDER)
    tok = E.Tok("bpe_morphpos", rng=random.Random(0))
    expect = [float(x) for x in kn_arrays(tok, manual, s0)]
    # The artifact stores float32, so the comparison tolerance is float32's.
    assert [float(x) for x in base[0]] == pytest.approx(expect, abs=1e-5)
    again, _ = S.crossfit_prior([s0, s1], folds=2, log=lambda *a: None)
    assert [float(x) for x in base[0]] == pytest.approx(
        [float(x) for x in again[0]], abs=0.0)
    # A different other-fold sentence must move the prior.
    other, _ = S.crossfit_prior([s0, st["grid"][2]], folds=2,
                                log=lambda *a: None)
    assert any(abs(float(a) - float(b)) > 1e-9
               for a, b in zip(base[0], other[0]))


def test_prior_artifact_matches_the_grid():
    pr = S.load_prior()
    assert pr.meta["folds"] == S.KN_FOLDS
    assert pr.meta["order"] == S.KN_ORDER
    assert sum(pr.lengths) == pr.flat.size
    assert len(pr.lengths) == len(S.L.streams()["grid"])
    assert all(float(x) <= 0.0 for x in pr.for_index(0))


def test_anchor_loss_is_the_registered_ce_at_lambda_zero():
    torch.manual_seed(0)
    model = S.E37LM(40, 16, use_char=False, use_kn=True, dropout=0.0)
    model.rho.data.fill_(-100.0)          # sigmoid(-100) ~ 4e-44
    u = torch.randint(4, 40, (2, 9))
    u[0, 7:] = 2
    kn = torch.full((2, 8), -6.0)
    cfg = {"label_smoothing": 0.05}
    got = float(N.loss37(model, u, None, None, kn, cfg, pad_id=2))
    logits = N.logits37(model, u, None, None)
    import torch.nn.functional as F
    want = float(F.cross_entropy(logits[:, :-1].reshape(-1, 40),
                                 u[:, 1:].reshape(-1), ignore_index=2,
                                 label_smoothing=0.05))
    assert abs(got - want) < 1e-5


def test_anchor_loss_uses_the_prior():
    nll = torch.tensor([[2.0, 3.0]])
    kn = torch.tensor([[-0.5, -8.0]])
    model = S.E37LM(10, 8, use_char=False, use_kn=True)
    with torch.no_grad():
        model.rho.fill_(2.0)             # lambda ~ 0.88
    u = torch.tensor([[4, 5, 6]])
    torch.manual_seed(1)
    before = float(N.loss37(model, u, None, None, torch.zeros(1, 2),
                            {"label_smoothing": 0.0}, 2))
    after = float(N.loss37(model, u, None, None, torch.full((1, 2), -12.0),
                           {"label_smoothing": 0.0}, 2))
    assert after > before, "a bad prior must raise the loss"


def test_jobs_and_paths():
    jobs = P.jobs()
    assert len(jobs) == 160
    assert sum(1 for j in jobs if j["seed"] in S.SEEDS) == 120
    assert sum(1 for j in jobs if j["seed"] in S.CONFIRM_SEEDS) == 40
    # The confirmation block contains 2 new arms and 2 re-trained baselines.
    assert sum(1 for j in jobs
               if j["seed"] in S.CONFIRM_SEEDS and j["arm"] in S.ARMS) == 20
    a = P.path_for({"arm": "bpe_own", "seed": 3})
    b = P.path_for({"arm": "bpe_own", "seed": 30})
    assert a.parent.name == "e35_run" and b.parent.name == "e37_run"
    c = P.path_for({"arm": "bpe_charpos", "seed": 3})
    assert c.parent.name == "e37_run"
    assert P.tag({"arm": "bpe_charpos", "seed": 3}) == \
        "bpe_charpos_s3_grid_ep8"


def test_stopping_rule(tmp_path):
    (tmp_path / "results" / "e35_run").mkdir(parents=True)
    (tmp_path / "results" / "e37_run").mkdir(parents=True)
    vals = {"bpe_charpos_knanchor": 2.40, "bpe_morphpos": 2.45,
            "bpe_knanchor": 2.46, "bpe_own": 2.51,
            "bpe_charpos": 2.41, "bpe_charpos_misaligned": 2.44}
    def write(arm, folder, s, plain, interp):
        (tmp_path / "results" / folder / f"{arm}_s{s}_grid_ep8.json").write_text(
            json.dumps({"arm": arm, "seed": s, "c1_doc_bpc": plain,
                        "c1_interp": interp, "epochs": 8}))

    for arm, v in vals.items():
        folder = "e35_run" if arm in ("bpe_own", "bpe_morphpos") else "e37_run"
        for s in range(5):
            write(arm, folder, s, v + 0.01 * s, v + 0.01 * s + 0.30)
    st = P.stopping_status(tmp_path)
    assert st["evaluated"] is True
    assert st["triggered"] is False

    # Regression: P1 is registered on the interpolated endpoint, so a wild
    # *plain* P1 must not fire the rule (this is the bug that stopped the grid).
    folder = "e37_run"
    for s in range(5):
        write("bpe_charpos_knanchor", folder, s,
              2.40 + (0.9 if s % 2 else -0.9), 2.70 + 0.01 * s)
    assert P.stopping_status(tmp_path)["triggered"] is False

    # P3 is registered on the plain endpoint, so there the rule must fire.
    for s in range(5):
        write("bpe_charpos", folder, s,
              2.41 + (0.5 if s % 2 else -0.5), 2.71 + 0.01 * s)
    assert P.stopping_status(tmp_path)["triggered"] is True
