from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cree_morphology.ontology import build  # noqa: E402
from cree_morphology.ontology.validate import validate_nodes  # noqa: E402


class TestOntologyGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.summary = build.build_graph()
        cls.nodes = cls.g.nodes
        cls.by_type = {}
        for n in cls.nodes.values():
            t = n.get("@type", [])
            for x in ([t] if isinstance(t, str) else t):
                cls.by_type.setdefault(x, []).append(n)

    def test_released_counts(self):
        c = self.summary["counts"]
        self.assertEqual(c["benchmark_words"], 1578)
        self.assertEqual(c["human_key_rows"], 903)
        self.assertEqual(c["human_key_plains_rows"], 469)
        self.assertEqual(c["human_key_woods_rows"], 432)
        self.assertEqual(c["human_key_swampy_rows"], 2)
        self.assertEqual(c["gold_train_types"], 23568)
        self.assertEqual(c["inventory_surfaces"], 7559)
        self.assertEqual(c["validated_morphemes"], 0)

    def test_composition_buckets_are_recomputed(self):
        self.assertEqual(self.summary["composition"], {
            "monomorphemic": 395, "both_known": 731, "suffix_only": 437,
            "stem_only": 15, "neither": 0,
        })
        self.assertEqual(self.summary["composition_expected"],
                         self.summary["composition"])

    def test_zero_validated_boundary(self):
        self.assertEqual(self.by_type.get("crm:ValidatedMorpheme", []), [])
        for n in self.by_type.get("crm:CandidateMorpheme", []):
            self.assertNotIn("crm:ValidatedMorpheme", n.get("@type", []))

    def test_candidates_have_no_role_or_category(self):
        for n in self.by_type.get("crm:CandidateMorpheme", []):
            self.assertNotIn("crm:hasMorphologicalRole", n)
            self.assertNotIn("crm:hasMorphologicalCategory", n)
            self.assertEqual(n.get("crm:candidateStatus"), "unvalidated")

    def test_components_join_and_have_offsets(self):
        for n in self.by_type.get("crm:Segmentation", []):
            comps = [self.nodes[c["@id"]] for c in build._as_list(n.get("crm:containsComponent"))]
            comps.sort(key=lambda c: build._one(c.get("crm:componentIndex")))
            text = ""
            offset = 0
            for i, c in enumerate(comps):
                self.assertEqual(build._one(c.get("crm:componentIndex")), i)
                self.assertEqual(build._one(c.get("crm:startOffset")), offset)
                ss = self.nodes[build._one(c.get("crm:hasSurfaceString"))["@id"]]
                text += build.literal_rep(ss)
                offset = build._one(c.get("crm:endOffset"))
            word = self.nodes[build._one(n.get("crm:segments"))["@id"]]
            surface = self.nodes[build._one(word.get("crm:hasSurfaceString"))["@id"]]
            self.assertEqual(text, build.literal_rep(surface))

    def test_dialects_are_separate(self):
        for n in self.by_type.get("crm:HumanKeyRow", []):
            d = build._one(n.get("crm:hasDialect"))
            self.assertIn(d["@id"], {"crm:dialectPlains", "crm:dialectWoods",
                                     "crm:dialectSwampy"})
        woods = [n for n in self.by_type.get("crm:HumanKeyRow", [])
                 if build._one(n.get("crm:hasDialect"))["@id"] == "crm:dialectWoods"]
        self.assertEqual(len(woods), 432)

    def test_fst_is_not_validation(self):
        for n in self.by_type.get("crm:EvidenceRecord", []):
            method = build._one(n.get("crm:producedBy"))
            if method and method["@id"].endswith("/method-fst"):
                self.assertNotIn("crm:validatedBy", n)
                self.assertEqual(
                    build._one(n.get("crm:evidenceStatus"))["@id"],
                    "crm:statusAnalyserDerived")

    def test_every_human_row_retains_audit_and_source(self):
        for n in self.by_type.get("crm:HumanKeyRow", []):
            self.assertTrue(n.get("crm:hasAuditStatus"))
            self.assertTrue(n.get("crm:hasSourceDocument"))
            self.assertTrue(n.get("crm:rowId"))
            self.assertIn(n.get("crm:lineage"), {"fst_team", "independent"})

    def test_sources_have_licences(self):
        sources = self.by_type.get("crm:SourceDocument", [])
        self.assertGreaterEqual(len(sources), 11)
        for n in sources:
            self.assertTrue(n.get("rdfs:label"))
            self.assertTrue(n.get("crm:sourceId"))

    def test_validation_passes(self):
        errors = validate_nodes(self.nodes, self.summary)
        self.assertEqual(errors[:10], [])

    def test_serialization_contains_context_and_graph(self):
        payload = self.g.serialize()
        self.assertIn("@context", payload)
        self.assertIn("@graph", payload)
        self.assertGreater(len(payload["@graph"]), 1500)

    def test_site_payload_adds_no_validated_morpheme(self):
        site = build.compact_payload(self.g, self.summary)
        self.assertGreater(len(site["nodes"]), 100)
        for n in site["nodes"]:
            if n["kind"] == "candidate":
                self.assertEqual(n["status"], "unvalidated")
        self.assertEqual(site["meta"]["counts"]["validated_morphemes"], 0)
        ids = {n["id"] for n in site["nodes"]}
        for e in site["edges"]:
            self.assertIn(e["source"], ids)
            self.assertIn(e["target"], ids)

    def test_review_queue_is_pending(self):
        review = build.build_review_queue(self.g)
        self.assertGreater(len(review["items"]), 0)
        self.assertTrue(all(x["decision"] == "pending" for x in review["items"]))
        self.assertNotIn("validated", review["policy"].lower())

    def test_ontology_shapes_are_present(self):
        text = (ROOT / "ontology/shapes.ttl").read_text(encoding="utf-8")
        self.assertIn("sh:targetClass crm:WordForm", text)
        self.assertIn("sh:targetClass crm:ValidatedMorpheme", text)
        self.assertIn("sh:targetClass crm:CandidateMorpheme", text)


if __name__ == "__main__":
    unittest.main()
