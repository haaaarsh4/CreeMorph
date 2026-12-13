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

import e36_lib as S  # noqa: E402
import e36_program as P  # noqa: E402

CFG = {"width": 32, "depth": 1, "dropout": 0.0, "weight_decay": 0.1,
       "label_smoothing": 0.0, "schedule": "constant"}
ARMS = ("bpe_morphpos_morf", "bpe_learnpos", "bpe_learnpos_misaligned")


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("e36_e2e")
    runs, dumps = root / "runs", root / "dumps"
    runs.mkdir()
    dumps.mkdir()
    recs = {}
    for arm in ARMS:
        cmd = P.command_for({"arm": arm, "seed": 0}, runs, CFG, epochs=1,
                            max_sents=60, smoke=True, dump_batches=2,
                            dump_dir=dumps, no_kn=True, no_items=True,
                            warm_steps=5, enc_dir=root / "enc")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
        path = runs / f"{arm}_s0_grid_ep1.json"
        assert path.exists(), proc.stdout[-2000:]
        recs[arm] = json.loads(path.read_text(encoding="utf-8"))
    return root, dumps, recs


def test_every_arm_trained_and_fingerprinted(smoke_runs):
    _root, _dumps, recs = smoke_runs
    runners = {r["runner_sha256"] for r in recs.values()}
    assert len(runners) == 1
    for arm, rec in recs.items():
        assert rec["arm"] == arm
        assert rec["not_findings"] is True
        assert rec["windows"] > 0
        assert isinstance(rec["class_stream_sha256"], str)
        assert isinstance(rec["scored_stream_sha256"], str)
        assert rec["c1_doc_bpc"] > 0
        assert rec["warm_start"].get("steps", 0) == (5 if rec["mode"] == "learned" else 0)


def test_static_dump_is_the_map_stream(smoke_runs, tmp_path):
    root, dumps, _recs = smoke_runs
    rows = [json.loads(line) for line in
            (dumps / "bpe_morphpos_morf.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["pos_kind"] == "class-ids"

    # The first dumped batch is the first 16 training windows, in order.
    import e31_lib as L
    src = L.streams()["grid"][:60]
    tok = S.tokenizer("bpe_morphpos_morf")
    wins = S.windows36(tok, src)
    width = max(len(w[0]) for w in wins[:16])
    u, p = S.make_batch36(wins[:16], tok, torch.device("cpu"))
    dumped_u = torch.tensor(rows[0]["u"])
    assert dumped_u.shape == u.shape
    assert torch.equal(dumped_u, u)
    assert rows[0]["pos"] == p.tolist()


def test_learned_dump_is_a_distribution(smoke_runs):
    _root, dumps, _recs = smoke_runs
    for arm in ("bpe_learnpos", "bpe_learnpos_misaligned"):
        rows = [json.loads(line) for line in
                (dumps / f"{arm}.jsonl").read_text().splitlines()]
        assert rows
        for row in rows:
            assert row["pos_kind"] == "distribution"
            assert row["pos_argmax"]
            for total in row["pos_rowsum"]:
                assert abs(total - 1.0) < 1e-3, (arm, total)
            flat = [v for r in row["pos_argmax"] for v in r]
            assert min(flat) >= 0 and max(flat) < S.N_OUT


def test_the_two_learned_warm_starts_differ(smoke_runs):
    _root, _dumps, recs = smoke_runs
    a = recs["bpe_learnpos"]["class_stream_sha256"]
    b = recs["bpe_learnpos_misaligned"]["class_stream_sha256"]
    assert a != b
    assert recs["bpe_learnpos"]["map_sha256"] != (
        recs["bpe_learnpos_misaligned"]["misaligned_map_sha256"])
