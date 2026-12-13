from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e31_lib as L  # noqa: E402
import e32_lib as E  # noqa: E402
import e34_lib as U  # noqa: E402
import e34_program as P  # noqa: E402

RES = ROOT / "results"


def test_freeze_gate_passes():
    rows = P.verify_freeze()
    for rel in P.REQUIRED:
        assert rel in rows
        assert rows[rel]["bytes"] == (ROOT / rel).stat().st_size


def test_frozen_copy_is_read_only_and_identical():
    copy = ROOT / "docs" / "frozen" / "PREREGISTRATION_E34.md"
    assert copy.exists()
    assert copy.stat().st_mode & 0o222 == 0
    assert copy.read_bytes() == (ROOT / "docs" / "PREREGISTRATION_E34.md").read_bytes()


def test_tampered_preregistration_is_refused(tmp_path):
    base = tmp_path
    for rel in ("docs", "results/e34_items", "results/e34_tokenizers"):
        (base / rel).mkdir(parents=True, exist_ok=True)
    (base / "docs" / "E34_FREEZE_LOG.md").write_text(
        (ROOT / "docs" / "E34_FREEZE_LOG.md").read_text(), encoding="utf-8")
    (base / "docs" / "PREREGISTRATION_E34.md").write_text("tampered\n",
                                                          encoding="utf-8")
    with pytest.raises(P.FreezeError):
        P.verify_freeze(base)


def test_grid_counts_and_tags():
    jobs = P.grid()
    counts = {}
    for j in jobs:
        counts[j["phase"]] = counts.get(j["phase"], 0) + 1
    assert counts == {"control": 20, "capacity": 30, "vocab": 12}
    tags = [P.tag(j) for j in jobs]
    assert len(tags) == len(set(tags)) == len(jobs)


def test_tune_grid_is_twelve_by_six():
    jobs = P.tune_jobs()
    assert len(jobs) == 72  # six arms x twelve configurations


def test_floors_come_from_the_power_file():
    power = json.loads((RES / "e34_power.json").read_text(encoding="utf-8"))
    assert power["max_sd"]["arm"] == "unigram_sample"
    assert power["max_sd"]["sd_paired_diff"] == 0.0802
    assert power["phases"]["exploration"]["floor_registered"] == 0.15
    assert power["phases"]["confirmation"]["floor_registered"] == 0.09


def test_control_uses_the_e32_frozen_config():
    cfg, source = P.config_for({"phase": "control", "arm": "bpe_morphpos_shuf",
                                "seed": 0})
    e32 = json.loads((RES / "e32_tuning.json").read_text())["configs"]["bpe_morphpos"]
    assert cfg["width"] == e32["width"]
    assert cfg["dropout"] == e32["dropout"]
    assert cfg["weight_decay"] == e32["weight_decay"]
    assert cfg["depth"] == 4 and cfg["schedule"] == "constant"
    assert source.startswith("e32_tuning")


def test_config_guard_rejects_unknown_schedule():
    cfg = dict(U.GRID[0], schedule="banana")
    with pytest.raises(SystemExit):
        U.check_cfg(cfg)


def test_no_confirmation_seed_is_used():
    P.audit_seeds()  # raises if a stored run uses 20-29


def test_shuffle_changes_features():
    words = ["nipâw", "kîsinâw", "môniyâw"] * 3
    plain = E.Tok("bpe_morphpos", rng=random.Random(3))
    shuf = E.Tok("bpe_morphpos_shuf", rng=random.Random(3))
    i1, c1, p1, a1 = plain.encode_full(words)
    i2, c2, p2, a2 = shuf.encode_full(words, shuffle=True)
    assert i1 == i2                      # the units do not move
    assert c1 == c2
    assert a1 == a2                      # boundary labels do not move
    assert p1 != p2                      # the position classes do
    # A permutation relabels values: the sorted counts stay equal.
    from collections import Counter
    assert sorted(Counter(p1).values()) == sorted(Counter(p2).values())
    assert Counter(p1)[E.SPECIAL_POS] == Counter(p2)[E.SPECIAL_POS]
    # deterministic: a fixed permutation, not a per-call shuffle
    i3, c3, p3, a3 = shuf.encode_full(words, shuffle=True)
    assert p2 == p3 and i2 == i3
    # without the flag the control is identical to its parent
    i4, c4, p4, a4 = shuf.encode_full(words, shuffle=False)
    assert (i4, c4, p4, a4) == (i1, c1, p1, a1)


def test_shuffle_permutation_is_a_bijection():
    tok = E.Tok("bpe_morphpos_shuf", rng=random.Random(7))
    assert sorted(tok.class_perm) == list(range(E.N_POS))
    plain = E.Tok("bpe_morphpos", rng=random.Random(7))
    assert plain.class_perm == list(range(E.N_POS))


def test_stored_e33_control_was_identical_to_parent():
    a = json.loads((RES / "e33_run" / "bpe_morphpos_shuf_s0_grid_ep8.json").read_text())
    b = json.loads((RES / "e32_run" / "bpe_morphpos_s0_grid_ep8.json").read_text())
    assert a["c1_doc_bpc"] == b["c1_doc_bpc"]
    assert a["doc_items"] == b["doc_items"]


def test_char_and_byte_denominators_count_characters():
    sents = L.streams()["grid"]
    char = U.tokenizer("char", rng=random.Random(0), sents=sents)
    byte = U.tokenizer("byte", rng=random.Random(0), sents=sents)
    for words in sents[:10]:
        _i, cc, _p, _a = char.encode_full(words)
        _i, cb, _p, _a = byte.encode_full(words)
        want = sum(len(w) for w in words)
        assert sum(cc) == want + len(words)      # +1 for each ▁ target
        assert sum(cb) == want + len(words)      # bytes, not characters
    assert len(byte.vocab) == 4 + 256
    assert len(char.vocab) == 4 + len(U.char_alphabet(sents)) == 4 + 38


def test_vocab_payloads_are_the_registered_sizes():
    for size in (512, 2048, 4096):
        for arm in ("bpe", "unigram"):
            path = RES / "e34_tokenizers" / f"{arm}_{size}.json"
            payload = json.loads(path.read_text())
            assert len(payload["pieces"]) == size == len(set(payload["pieces"]))


def test_items_are_new_seen_and_frozen():
    payload = json.loads((RES / "e34_items" / "items.json").read_text())
    items = payload["items"]
    assert len(items) == 300
    assert all(len(it["candidates"]) == 20 for it in items)
    assert all(it["ending"] in it["candidates"] for it in items)
    assert all(it["word"] == it["stem"] + it["ending"] for it in items)
    assert all(it["word"] not in P_item_types() for it in items)
    digest = (RES / "e34_items" / "items_sha256.txt").read_text().strip()
    assert digest == P.sha256(RES / "e34_items" / "items.json")
    rows = P.freeze_rows((ROOT / "docs" / "E34_FREEZE_LOG.md").read_text())
    assert rows["results/e34_items/items.json"]["sha256"] == digest


def P_item_types() -> set[str]:
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def build() -> set[str]:
        sents = [d["words"] for d in L.read_lm(L.DATA / "lm_train.jsonl")]
        return {w for words in sents for w in words}

    return build()


def test_item_scoring_aligns_and_scores():
    import torch
    import e34_neural as N

    items = json.loads((RES / "e34_items" / "items.json").read_text())["items"][:2]
    tok = U.tokenizer("char", rng=random.Random(0),
                      sents=L.streams()["grid"][:20])
    cfg = dict(width=8, depth=1, dropout=0.0, weight_decay=0.01,
               label_smoothing=0.0, schedule="constant")
    model = U.build("char", cfg, 0, tok).to("cpu")
    out = N.score_items(model, tok, "cpu", items)
    assert set(out) == {it["id"] for it in items}
    for rec in out.values():
        assert len(rec["candidates"]) == 20
        assert rec["argmin"] is not None
        vals = [v for v in rec["candidates"].values() if v is not None]
        assert vals and all(v >= 0 for v in vals)
        assert math.isfinite(min(vals))


def test_partial_run_is_not_finished(tmp_path):
    job = {"phase": "capacity", "arm": "bpe", "seed": 0}
    d = tmp_path / "results" / "e34_run" / "capacity"
    d.mkdir(parents=True)
    p = d / "bpe_s0_grid_ep8.json"
    p.write_text(json.dumps({"arm": "bpe", "seed": 0, "epochs": 8,
                             "status": "partial", "c1_doc_bpc": 3.0}))
    assert P.finished(job, tmp_path) is False
    p.write_text(json.dumps({"arm": "bpe", "seed": 0, "epochs": 8,
                             "c1_doc_bpc": 3.0}))
    assert P.finished(job, tmp_path) is True
    p.write_text(json.dumps({"arm": "bpe", "seed": 0, "epochs": 2,
                             "c1_doc_bpc": 3.0}))
    assert P.finished(job, tmp_path) is False
