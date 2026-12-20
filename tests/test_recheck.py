"""Publication and coverage contracts. No private files or model operations."""
import json
import unittest
from collections import defaultdict
from pathlib import Path

from campaign.plan import LANGS, SEEDS


class Publication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path("docs/recheck.json").read_bytes())

    def test_public_fields_only(self):
        self.assertEqual(set(self.data), {
            "schema", "date", "split", "adapter", "seeds", "positions_per_evaluation",
            "new_evaluations", "rows", "means",
        })
        self.assertEqual(self.data["split"], "development")
        self.assertEqual(self.data["seeds"], list(SEEDS))
        self.assertEqual(self.data["positions_per_evaluation"], 60960)
        for section in ("rows", "means"):
            for row in self.data[section]:
                method = row["method"]
                warm = method in ("simple", "simct", "sft")
                allowed = {"method", "seconds", "macro", "langs", "updates" if warm else "targets"}
                if section == "rows":
                    allowed.add("seed")
                    self.assertIn(row["seed"], SEEDS)
                    if warm:
                        allowed.update(["generation_seconds"] if method == "sft" else ["kept", "draws"])
                self.assertEqual(set(row), allowed)
                self.assertEqual(set(row["langs"]), set(LANGS))
                for scores in (row["macro"], *row["langs"].values()):
                    self.assertEqual(set(scores), {"top1", "top5", "nll", "bpb"})
                    self.assertTrue(all(type(v) is float for v in scores.values()))

    def test_only_complete_means(self):
        groups = defaultdict(set)
        for row in self.data["rows"]:
            key = row["method"], row.get("targets", row.get("updates"))
            self.assertNotIn(row["seed"], groups[key])
            groups[key].add(row["seed"])
        self.assertEqual(len(self.data["rows"]), 66)
        self.assertEqual(sum(r["method"] != "ce" for r in self.data["rows"]), 56)
        self.assertEqual(self.data["new_evaluations"], 56)
        self.assertEqual(groups["hkl", 2501120], {101, 211})
        self.assertNotIn(("pkl_fixed", 2501120), groups)
        self.assertEqual(groups["ce", 101120], {101})
        for method in ("alm-release", "uld-release", "nemo-release"):
            for n in (101120, 500480):
                self.assertEqual(groups[method, n], {101})
        expected = {("ce", 2501120), ("pkl", 2501120)}
        expected.update((m, n) for m in ("ce", "pkl", "pkl_fixed", "hkl")
                        for n in (500480, 1000960))
        expected.update((m, n) for m in ("sft", "simct", "simple") for n in (10, 20))
        self.assertEqual(len(self.data["means"]), len(expected))
        self.assertEqual({(r["method"], r.get("targets", r.get("updates")))
                          for r in self.data["means"]}, expected)
        for key in expected:
            self.assertEqual(groups[key], set(SEEDS))
