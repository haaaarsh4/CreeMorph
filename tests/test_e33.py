from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import e32_lib as E  # noqa: E402
import e33_program as P  # noqa: E402

DOC_FILES = ("docs/PREREGISTRATION_E33.md", "docs/AMENDMENT_E33_1.md",
             "docs/E33_FREEZE_LOG.md", "docs/frozen/PREREGISTRATION_E33.md")


class TestFreezeGate(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for rel in DOC_FILES:
            dst = self.tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
            os.chmod(dst, 0o644)   # the frozen copy is read-only on purpose

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_real_files_pass(self):
        rows = P.verify_freeze(ROOT)
        self.assertIn("docs/PREREGISTRATION_E33.md", rows)
        self.assertIn("docs/AMENDMENT_E33_1.md", rows)

    def test_copies_pass(self):
        rows = P.verify_freeze(self.tmp)
        self.assertEqual(rows["docs/PREREGISTRATION_E33.md"]["bytes"], 7784)

    def test_one_changed_byte_is_refused(self):
        p = self.tmp / "docs/PREREGISTRATION_E33.md"
        p.write_bytes(p.read_bytes() + b"\n")
        with self.assertRaises(P.FreezeError):
            P.verify_freeze(self.tmp)

    def test_changed_amendment_is_refused(self):
        p = self.tmp / "docs/AMENDMENT_E33_1.md"
        p.write_bytes(p.read_bytes().replace(b"80", b"81", 1))
        with self.assertRaises(P.FreezeError):
            P.verify_freeze(self.tmp)

    def test_frozen_copy_drift_is_refused(self):
        p = self.tmp / "docs/frozen/PREREGISTRATION_E33.md"
        p.write_bytes(p.read_bytes() + b"x")
        with self.assertRaises(P.FreezeError):
            P.verify_freeze(self.tmp)


class TestGrid(unittest.TestCase):
    def setUp(self):
        self.jobs = P.grid(ROOT)

    def test_eighty_runs(self):
        self.assertEqual(len(self.jobs), 80)

    def test_arm_counts(self):
        count = {}
        for j in self.jobs:
            count[j["arm"]] = count.get(j["arm"], 0) + 1
        self.assertEqual(count, {"samds_no_slot": 10, "samds_no_mdl": 10,
                                 "bpe": 10, "bpe_morphpos": 10,
                                 "bpe_morphpos_aux": 10,
                                 "bpe_morphpos_shuf": 20,
                                 "morf_marg_is_z": 10})

    def test_seed_roles(self):
        seeds = {j["arm"]: sorted(x["seed"] for x in self.jobs
                                  if x["arm"] == j["arm"])
                 for j in self.jobs}
        for arm in ("samds_no_slot", "samds_no_mdl", "morf_marg_is_z"):
            self.assertEqual(seeds[arm], list(range(10)))
        for arm in ("bpe", "bpe_morphpos", "bpe_morphpos_aux"):
            self.assertEqual(seeds[arm], list(range(10, 20)))
        self.assertEqual(seeds["bpe_morphpos_shuf"], list(range(20)))

    def test_tags_unique_and_eight_epochs(self):
        tags = [P.tag(j) for j in self.jobs]
        self.assertEqual(len(tags), len(set(tags)))
        self.assertTrue(all(t.endswith("_grid_ep8") for t in tags))

    def test_families(self):
        for j in self.jobs:
            self.assertEqual(j["family"],
                             "e31" if j["arm"].startswith("samds_no_") else "e32")

    def test_registered_budget(self):
        self.assertEqual(P.epochs_registered(ROOT), 8)


class TestConfigInheritance(unittest.TestCase):
    def test_e31_ablations_inherit_samds(self):
        parent = P.tuning_table("e31", ROOT)["samds"]
        for arm in ("samds_no_slot", "samds_no_mdl"):
            cfg, source = P.config_for(arm, "e31", ROOT)
            self.assertEqual(cfg, parent)
            self.assertEqual(source, "inherited:samds")
            self.assertNotIn(arm, P.tuning_table("e31", ROOT))

    def test_ablation_payload_is_one_switch(self):
        base = json.loads((ROOT / "results/e30_tokenizers/samds.json"
                           ).read_text(encoding="utf-8"))
        slot = json.loads((ROOT / "results/e31_tokenizers/samds_no_slot.json"
                           ).read_text(encoding="utf-8"))
        mdl = json.loads((ROOT / "results/e31_tokenizers/samds_no_mdl.json"
                          ).read_text(encoding="utf-8"))
        self.assertEqual(slot["config"], base["config"])
        self.assertEqual(slot["ablate"], "slot")
        self.assertEqual(mdl["ablate"], "mdl")
        self.assertEqual(len(mdl["pieces"]), 1024)
        diff = {k for k in mdl["config"] if mdl["config"][k] != base["config"][k]}
        self.assertEqual(diff, {"mdl_w"})
        self.assertEqual(mdl["config"]["mdl_w"], 0.0)

    def test_e32_shuffle_and_corrected_inherit_parents(self):
        table = P.tuning_table("e32", ROOT)
        for arm, parent in (("bpe_morphpos_shuf", "bpe_morphpos"),
                            ("morf_marg_is_z", "morf_samp_bestpath")):
            cfg, source = P.config_for(arm, "e32", ROOT)
            self.assertEqual(cfg, table[parent])
            self.assertEqual(source, f"inherited:{parent}")

    def test_conflicting_own_entry_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "results").mkdir()
            table = json.loads((ROOT / "results/e32_tuning.json"
                                ).read_text(encoding="utf-8"))
            table["configs"]["bpe_morphpos_shuf"]["dropout"] = 0.3
            (tmp / "results/e32_tuning.json").write_text(json.dumps(table),
                                                        encoding="utf-8")
            with self.assertRaises(SystemExit):
                P.config_for("bpe_morphpos_shuf", "e32", tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestAtomicAndPartial(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.job = {"family": "e32", "arm": "bpe", "seed": 0,
                    "stream": "grid", "epochs": 8}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_atomic_write_leaves_no_temp(self):
        p = self.tmp / "run.json"
        P.write_atomic(p, '{"a": 1}\n')
        self.assertEqual(json.loads(p.read_text()), {"a": 1})
        self.assertEqual([x.name for x in self.tmp.iterdir()], ["run.json"])

    def test_finished_accepts_a_complete_run(self):
        p = self.tmp / "run.json"
        p.write_text(json.dumps({"arm": "bpe", "seed": 0, "stream": "grid",
                                 "epochs": 8, "c1_doc_bpc": 2.9}))
        self.assertTrue(P.finished(p, self.job, 8))

    def test_partial_and_truncated_are_not_done(self):
        p = self.tmp / "run.json"
        for text in ('{"arm": "bpe", "status": "partial", "c1_doc_bpc": 1.0}',
                     '{"arm": "bpe", "seed": 0, "stream": "gr',
                     '{"arm": "bpe", "seed": 1, "stream": "grid",'
                     ' "epochs": 8, "c1_doc_bpc": 2.9}'):
            p.write_text(text)
            self.assertFalse(P.finished(p, self.job, 8), text)

    def test_missing_file_is_not_done(self):
        self.assertFalse(P.finished(self.tmp / "nope.json", self.job, 8))

    def test_registered_guard(self):
        P.guard_registered(8, 0, None)
        with self.assertRaises(SystemExit):
            P.guard_registered(1, 0, None)
        with self.assertRaises(SystemExit):
            P.guard_registered(8, 200, None)
        P.guard_registered(1, 200, Path("/tmp/e33-smoke-not-registered"))


class TestCorrectedMarginalWeight(unittest.TestCase):

    def setUp(self):
        self.alpha = 0.1
        self.sp = [-0.5, -2.4]
        self.logz1 = math.log(sum(math.exp(x) for x in self.sp))
        self.logz_a = math.log(sum(math.exp(self.alpha * x) for x in self.sp))

    def _total(self, corrected):
        return sum(
            math.exp(self.alpha * s - self.logz_a
                     + E.marginal_weight(s, self.logz_a, self.logz1,
                                         self.alpha, corrected))
            for s in self.sp)

    def test_corrected_weights_are_self_normalised(self):
        self.assertAlmostEqual(self._total(True), 1.0, places=12)

    def test_uncorrected_total_is_exp_minus_logz1(self):
        self.assertAlmostEqual(self._total(False), math.exp(self.logz1),
                               places=12)

    def test_difference_is_exactly_logz1(self):
        w_corr = E.marginal_weight(self.sp[0], self.logz_a, self.logz1,
                                   self.alpha, True)
        w_old = E.marginal_weight(self.sp[0], self.logz_a, self.logz1,
                                  self.alpha, False)
        self.assertAlmostEqual(w_old - w_corr, self.logz1, places=12)

    def test_new_arm_is_flagged_and_old_arm_is_not(self):
        self.assertTrue(E.ARMS["morf_marg_is_z"]["marginal_z"])
        self.assertNotIn("marginal_z", E.ARMS["morf_marg_is"])


if __name__ == "__main__":
    unittest.main()
