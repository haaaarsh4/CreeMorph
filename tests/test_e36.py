from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e30_samds  # noqa: E402
import e31_lib as L  # noqa: E402
import e32_lib as E  # noqa: E402
import e35_lib as G  # noqa: E402
import e36_lib as S  # noqa: E402
import e36_program as P  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return E.Tok("bpe_morphpos", rng=random.Random(0))


@pytest.fixture(scope="module")
def sample_words():
    st = L.streams()
    return [w for words in st["dev"][:40] for w in words][:60]


def test_arm_registry():
    assert len(S.ARMS) == 7
    assert set(S.ARMS_ORDER) == set(S.ARMS)
    assert len(S.STATIC_ARMS) == 3
    assert len(S.LEARNED_ARMS) == 4
    specs = {a: s for a, s in S.ARMS.items()}
    assert specs["bpe_learnpos"]["aux"] is False
    assert specs["bpe_learnpos_aux"]["aux"] is True
    for arm in ("bpe_learnpos", "bpe_learnpos_aux", "bpe_learnpos_misaligned",
                "bpe_learnpos_capacity"):
        assert specs[arm]["mode"] == "learned"
        assert specs[arm]["feature"] == "learned"
    for arm in S.STATIC_ARMS:
        assert specs[arm]["mode"] == "static"
        assert specs[arm]["source"] in S.SOURCES


def test_shared_config_is_e35s():
    assert S.shared_config() == G.SHARED_CONFIG
    assert S.arm_config("bpe_learnpos") == G.SHARED_CONFIG
    with pytest.raises(SystemExit):
        S.arm_config("not_an_arm")


def test_classes_match_tok_side(tok, sample_words):
    payload = E.samds_payload()
    for w in sample_words:
        ps = tok.pieces(w)
        a, al = tok.side(w, ps)
        b, bl = S.classes_from_spans(w, ps, e30_samds.encode_word(w, payload))
        assert a == b, w
        assert al == bl, w


def test_maps_cover_types_and_lengths(tok):
    for source in S.SOURCES:
        m = S.load_map(source)
        assert m.payload["types"] >= 190_000
        for w in ["nitastotin", "kimaskisina", "nimosôm", "tânisi"]:
            ps = tok.pieces(w)
            cls, lab = m.lookup(w, ps)
            assert len(cls) == len(ps) == len(lab)
            assert all(0 <= c < S.N_POS for c in cls)
            assert all(v in (0, 1) for v in lab)
    fst = S.load_map("fst").payload
    assert fst["how"]["one-morpheme-fallback"] > 0
    assert set(fst["how"]) == {"fst", "one-morpheme-fallback"}


def test_decode_segments_round_trips_labels():
    pieces = ["ki", "mas", "kisi", "na"]
    classes = [0, 1, 1, 0]          # classes 0-2 are rel 0: a boundary starts
    segs, offs = S.decode_segments("kimaskisina", pieces, classes)
    assert "".join(segs) == "kimaskisina"
    assert segs == ["ki", "mas", "kisi", "na"]
    assert offs == {2, 5, 9}


def test_decode_matches_map_labels(tok, sample_words):
    m = S.load_map("morfessor")
    for w in sample_words[:25]:
        ps = tok.pieces(w)
        cls, lab = m.lookup(w, ps)
        segs, offs = S.decode_segments(w, ps, cls)
        assert "".join(segs) == w
        at = 0
        expected = set()
        for p, l in zip(ps, lab):
            if l:
                expected.add(at)
            at += len(p)
        assert offs == expected, w


def test_windows36_slots_and_batch():
    tok = S.tokenizer("bpe_morphpos_morf")
    sents = [["nitastotin", "êkwa", "nimosôm"]]
    wins = S.windows36(tok, sents)
    assert wins
    for ids, _c, pos, _a, slots in wins:
        assert len(ids) == len(pos) == len(slots)
        for i, s in zip(ids, slots):
            assert (s is None) == (i in (tok.index[L.BOS], tok.index[L.EOS],
                                         tok.index[L.SPACE]))
            if i not in (tok.index[L.BOS], tok.index[L.EOS],
                         tok.index[L.SPACE]):
                assert 0 <= pos[ids.index(i)] < S.N_OUT
    u, p = S.make_batch36(wins[:2], tok, torch.device("cpu"))
    assert u.shape[0] == len(wins[:2])
    assert p.dtype == torch.long
    assert (p[0, :len(wins[0][2])] == torch.tensor(wins[0][2])).all()


def test_learned_batch_is_a_distribution():
    tok = S.tokenizer("bpe_learnpos")
    model = S.build_model({"width": 32, "depth": 1, "dropout": 0.0,
                           "weight_decay": 0.1, "label_smoothing": 0.0,
                           "schedule": "constant"}, 0, len(tok.vocab),
                          "bpe_learnpos")
    wins = S.windows36(tok, [["nitastotin"], ["kimaskisina"]])
    u, p = S.make_batch36(wins[:2], tok, torch.device("cpu"), model)
    assert p.shape == (len(wins[:2]), u.shape[1], S.N_OUT)
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-5)
    # a piece row is the encoder's softmax, not a one-hot class id
    assert p.dtype == torch.float32
    aux = S.aux_loss(model, wins[:2], tok, torch.device("cpu"))
    assert torch.isfinite(aux)


def test_warm_start_updates_the_encoder():
    tok = S.tokenizer("bpe_learnpos")
    model = S.build_model({"width": 32, "depth": 1, "dropout": 0.0,
                           "weight_decay": 0.1, "label_smoothing": 0.0,
                           "schedule": "constant"}, 0, len(tok.vocab),
                          "bpe_learnpos")
    before = model.encoder.head.weight.detach().clone()
    sents = [["nitastotin", "êkwa", "nimosôm", "maskisin"]]
    info = S.warm_start(model, tok, sents, torch.device("cpu"), steps=4,
                        seed=0)
    assert info["steps"] == 4
    assert info["final_ce"] is not None
    assert not torch.equal(before, model.encoder.head.weight.detach())


def test_encoder_classes_shape(tok):
    model = S.build_model({"width": 32, "depth": 1, "dropout": 0.0,
                           "weight_decay": 0.1, "label_smoothing": 0.0,
                           "schedule": "constant"}, 0, len(tok.vocab),
                          "bpe_learnpos")
    words = ["nitastotin", "kimaskisina"]
    cls = S.encoder_classes(model, tok, words, torch.device("cpu"))
    assert [len(c) for c in cls] == [len(tok.pieces(w)) for w in words]
    assert all(0 <= v < S.N_OUT for c in cls for v in c)


def test_e36lm_consumes_a_distribution():
    model = S.build_model({"width": 32, "depth": 2, "dropout": 0.0,
                           "weight_decay": 0.1, "label_smoothing": 0.0,
                           "schedule": "constant"}, 0, 64, "bpe_learnpos")
    u = torch.randint(4, 60, (2, 12))
    p = torch.rand(2, 12, S.N_OUT)
    p = p / p.sum(-1, keepdim=True)
    nll, h = E.lm_nll(model, u, p)
    assert nll.shape == (2, 11) and h.shape == (2, 12, 32)
    # long class ids still work: static arms share the module
    q = torch.randint(0, S.N_POS, (2, 12))
    assert E.lm_nll(model, u, q)[0].shape == (2, 11)


def _fake_runs(base: Path, c1: dict):
    (base / "results" / "e35_run").mkdir(parents=True, exist_ok=True)
    (base / "results" / "e36_run").mkdir(parents=True, exist_ok=True)
    for arm, vals in c1.items():
        folder = "e35_run" if arm in ("bpe_morphpos", "bpe_own") else "e36_run"
        for seed, val in enumerate(vals):
            rec = {"arm": arm, "seed": seed, "epochs": S.EPOCHS,
                   "c1_doc_bpc": val}
            (base / "results" / folder /
             f"{arm}_s{seed}_grid_ep{S.EPOCHS}.json").write_text(
                json.dumps(rec), encoding="utf-8")


def test_stopping_rule_triggers_and_clears(tmp_path):
    arms = ("bpe_morphpos", "bpe_own") + S.ARMS_ORDER
    calm = {a: [2.70, 2.72, 2.71, 2.73, 2.70] for a in arms}
    _fake_runs(tmp_path, calm)
    st = P.stopping_status(tmp_path)
    assert st["evaluated"] is True
    assert st["triggered"] is False
    # a single arm whose spread against its parent explodes stops the grid
    loud = dict(calm)
    loud["bpe_learnpos"] = [2.70, 2.90, 2.60, 2.95, 2.55]
    shutil.rmtree(tmp_path / "results")
    _fake_runs(tmp_path, loud)
    st = P.stopping_status(tmp_path)
    assert st["evaluated"] is True
    assert st["triggered"] is True
    assert st["sd"]["L1"] > P.STOP_THRESHOLD


def test_stopping_rule_is_not_evaluated_before_five_seeds(tmp_path):
    arms = ("bpe_morphpos", "bpe_own") + S.ARMS_ORDER
    _fake_runs(tmp_path, {a: [2.70, 2.72] for a in arms})
    st = P.stopping_status(tmp_path)
    assert st["evaluated"] is False
    assert st["triggered"] is False


def test_freeze_refuses_on_a_changed_prereg(tmp_path):
    for rel in P.REQUIRED:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    shutil.copy2(ROOT / "docs" / "E35_FREEZE_LOG.md",
                 tmp_path / "docs" / "E35_FREEZE_LOG.md")
    P.verify_freeze(tmp_path, need_maps=True)          # passes untouched
    with (tmp_path / "docs" / "PREREGISTRATION_E36.md").open("a",
                                                            encoding="utf-8") as fh:
        fh.write("\nlate edit\n")
    with pytest.raises(P.FreezeError):
        P.verify_freeze(tmp_path, need_maps=True)


def test_prereg_is_frozen_and_short():
    rows = P.verify_freeze(ROOT, need_maps=True)
    assert "docs/PREREGISTRATION_E36.md" in rows
    text = (ROOT / "docs" / "PREREGISTRATION_E36.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) < 60


def test_word_types_include_the_key_surfaces():
    types = set(S.word_types())
    for w in S.key_words()[:50]:
        assert w in types


def test_every_arm_has_a_registered_config():
    for arm in S.ARMS_ORDER:
        assert S.arm_config(arm) == G.SHARED_CONFIG
