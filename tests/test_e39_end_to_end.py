from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e31_lib as L  # noqa: E402
import e39_lib as S  # noqa: E402
import e39_program as P  # noqa: E402

CFG = {"width": 32, "depth": 1, "dropout": 0.0, "weight_decay": 0.1,
       "label_smoothing": 0.0, "schedule": "constant"}
ARMS = ("bpe_4096", "bpe_4096_char", "bpe_4096_mis")


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("e39_e2e")
    runs, dumps = root / "runs", root / "dumps"
    runs.mkdir()
    dumps.mkdir()
    recs = {}
    for arm in ARMS:
        cmd = P.command_for({"arm": arm, "seed": 0}, runs, CFG, epochs=1,
                            max_sents=60, smoke=True, dump_batches=2,
                            dump_dir=dumps, no_items=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        path = runs / f"{arm}_s0_grid_ep1.json"
        assert path.exists(), proc.stdout[-2000:]
        recs[arm] = json.loads(path.read_text(encoding="utf-8"))
    return root, dumps, recs


def test_every_arm_trained_and_fingerprinted(smoke_runs):
    _root, _dumps, recs = smoke_runs
    runner = {r["runner_sha256"] for r in recs.values()}
    assert len(runner) == 1
    for arm, rec in recs.items():
        assert rec["arm"] == arm
        assert rec["not_findings"] is True
        assert rec["windows"] > 0
        assert rec["c1_doc_bpc"] > 0
        assert isinstance(rec["class_stream_sha256"], str)
        assert rec["feature_stream_kind"] in ("none", "char-channel")
        if arm == "bpe_4096":
            assert rec["feature_units"] == 0
            assert rec["feature_stream_kind"] == "none"
        else:
            assert rec["feature_units"] > 0
            assert rec["feature_characters"] > 0


def test_dumped_batches_are_what_the_model_saw(smoke_runs):
    _root, dumps, _recs = smoke_runs
    src = L.streams()["grid"][:60]
    for arm in ARMS:
        rows = [json.loads(line) for line in
                (dumps / f"{arm}.jsonl").read_text().splitlines()]
        assert len(rows) == 2
        tok = S.Tok39(arm)
        wins = S.windows39(tok, src)[:16]
        u, (cid, bnd, pos), cmask, _kn = S.S37.make_batch37(
            wins, tok, torch.device("cpu"))
        row = rows[0]
        assert torch.equal(torch.tensor(row["u"]), u)
        assert torch.equal(torch.tensor(row["cmask"]), cmask)
        assert torch.equal(torch.tensor(row["cid"]), cid)
        assert torch.equal(torch.tensor(row["bnd"]), bnd)
        assert torch.equal(torch.tensor(row["pos"]), pos)


def test_the_character_channel_is_applied_and_differs(smoke_runs):
    _root, dumps, recs = smoke_runs
    rows = [json.loads(line) for line in
            (dumps / "bpe_4096_char.jsonl").read_text().splitlines()]
    mask = torch.tensor(rows[0]["cmask"])
    cid = torch.tensor(rows[0]["cid"])
    assert bool(mask.any())
    assert int((cid.sum(-1) > 0)[mask].all()) == 1
    assert int(cid[~mask].sum()) == 0
    a = recs["bpe_4096_char"]["feature_stream_sha256"]
    b = recs["bpe_4096_mis"]["feature_stream_sha256"]
    assert a != b
    assert recs["bpe_4096"]["feature_stream_sha256"] != a
