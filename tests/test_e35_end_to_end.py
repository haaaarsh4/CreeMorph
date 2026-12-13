from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e31_lib as L  # noqa: E402
import e32_lib as E  # noqa: E402
import e35_lib as G  # noqa: E402
import e35_program as P  # noqa: E402

SMOKE = ROOT / "results" / "e35_smoke"
ARMS = ("bpe_morphpos", "bpe_morphpos_misaligned", "bpe_morphpos_capacity")
PAD = E.Tok("bpe_morphpos", rng=random.Random(0)).index[L.PAD]


def free_gpu() -> str:
    try:
        state = P.gpu_memory()
    except Exception:
        return "0"
    return str(max(state, key=lambda i: state[i][0] - state[i][1]))


@pytest.fixture(scope="module")
def smoke() -> dict:
    args = SimpleNamespace(gpus=free_gpu())
    rc = P.smoke(args)
    assert rc == 0
    runs = {arm: SMOKE / "runs" / f"{arm}_s0_grid_ep1.json" for arm in ARMS}
    dumps = {arm: SMOKE / "dumps" / f"{arm}.jsonl" for arm in ARMS}
    for p in list(runs.values()) + list(dumps.values()):
        assert p.exists(), p
    return {"runs": runs, "dumps": dumps}


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def pairs_from_dumps(smoke: dict, feature_only: bool = False
                     ) -> list[tuple[int, int]]:
    real = records(smoke["dumps"]["bpe_morphpos"])
    mis = records(smoke["dumps"]["bpe_morphpos_misaligned"])
    out = []
    for a, b in zip(real, mis):
        assert a["u"] == b["u"]          # same windows, so the classes align
        for urow, prow, qrow in zip(a["u"], a["pos"], b["pos"]):
            for u, p, q in zip(urow, prow, qrow):
                if u == PAD:
                    continue
                if p == G.SPECIAL_POS or q == G.SPECIAL_POS:
                    # The sentinel is identical by construction, in every arm;
                    # E35_AMENDMENT_1 defines the metric on the 12 classes.
                    assert p == q == G.SPECIAL_POS
                    if feature_only:
                        continue
                out.append((p, q))
    return out


def mi_and_entropy(pairs: list[tuple[int, int]]) -> tuple[float, float, float]:
    n = len(pairs)
    cx, cy, cxy = Counter(), Counter(), Counter()
    for a, b in pairs:
        cx[a] += 1
        cy[b] += 1
        cxy[(a, b)] += 1
    h = -sum(c / n * math.log2(c / n) for c in cx.values())
    mi = sum(c / n * math.log2(c * n / (cx[a] * cy[b]))
             for (a, b), c in cxy.items())
    differ = sum(c for (a, b), c in cxy.items() if a != b) / n
    return mi, h, differ


def test_three_runs_share_one_runner_file(smoke):
    want = hashlib.sha256((ROOT / "code" / "e35_neural.py").read_bytes()).hexdigest()
    seen = set()
    for arm, p in smoke["runs"].items():
        rec = json.loads(p.read_text())
        assert rec["runner_sha256"] == want
        assert rec["feature"] == G.ARMS[arm]["feature"]
        assert rec["not_findings"] is True
        seen.add(rec["runner_sha256"])
    assert len(seen) == 1


def test_run_json_fingerprints_differ_between_arms(smoke):
    fp = {}
    for arm, p in smoke["runs"].items():
        rec = json.loads(p.read_text())
        fp[arm] = (rec["class_stream_sha256"], rec["scored_stream_sha256"])
        assert isinstance(fp[arm][0], str) and len(fp[arm][0]) == 64
        assert isinstance(fp[arm][1], str) and len(fp[arm][1]) == 64
    assert fp["bpe_morphpos"][0] != fp["bpe_morphpos_misaligned"][0]
    assert fp["bpe_morphpos"][0] != fp["bpe_morphpos_capacity"][0]
    assert fp["bpe_morphpos"][1] != fp["bpe_morphpos_misaligned"][1]
    assert fp["bpe_morphpos"][1] != fp["bpe_morphpos_capacity"][1]


def test_training_fingerprint_is_the_stream_the_runner_trained_on(smoke):
    src = L.streams()["grid"][:300]
    for arm, p in smoke["runs"].items():
        tok = G.tokenizer(G.ARMS[arm]["feature"], mmap=G.load_map())
        wins = E.windows_for(tok, src)
        want = G.fingerprint([w[2] for w in wins])["sha256"]
        assert json.loads(p.read_text())["class_stream_sha256"] == want, arm


def test_dumps_show_the_real_and_misaligned_features_were_fed(smoke):
    real = records(smoke["dumps"]["bpe_morphpos"])
    mis = records(smoke["dumps"]["bpe_morphpos_misaligned"])
    assert len(real) == len(mis) == 3
    for a, b in zip(real, mis):
        assert a["feature"] == "real" and b["feature"] == "misaligned"
        assert a["u"] == b["u"]
        assert a["pos"] != b["pos"]
    allp = pairs_from_dumps(smoke)
    mi_a, h_a, differ_a = mi_and_entropy(allp)
    pairs = pairs_from_dumps(smoke, feature_only=True)
    mi, h_real, differ = mi_and_entropy(pairs)
    print(f"\n  all non-pad: n {len(allp)} H {h_a:.4f} MI {mi_a:.4f} "
          f"MI/H {mi_a / h_a:.4f} differ {differ_a:.4f} (sentinel included)")
    print(f"  feature classes (amended): n {len(pairs)} H {h_real:.4f} "
          f"MI {mi:.4f} MI/H {mi / h_real:.4f} differ {differ:.4f}")
    assert differ >= 0.5, differ
    assert mi < 0.25 * h_real, (mi, h_real)


def test_capacity_feature_differs_from_real(smoke):
    real = records(smoke["dumps"]["bpe_morphpos"])
    cap = records(smoke["dumps"]["bpe_morphpos_capacity"])
    differ = total = 0
    for a, b in zip(real, cap):
        assert a["u"] == b["u"]
        for urow, prow, qrow in zip(a["u"], a["pos"], b["pos"]):
            for u, p, q in zip(urow, prow, qrow):
                if u == PAD:
                    continue
                differ += int(p != q)
                total += 1
    print(f"\n  capacity vs real: {differ}/{total} = {differ / total:.4f} differ")
    assert differ / total >= 0.5, differ / total
