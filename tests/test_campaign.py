"""Clean-clone checks for scheduling, reporting and public data. No GPU or network."""

import json
import unittest
from collections import Counter
from pathlib import Path

from campaign.plan import GATES, LANGS, METHODS, SEEDS, TAGS, plan
from reports.aggregate import clean
from reports.day import group


class Campaign(unittest.TestCase):
    def test_complete_and_monotone(self):
        jobs = list(plan())
        prior = [(101, "lora", method, 3910) for method in METHODS]
        self.assertEqual(len(jobs), 87)
        all_jobs = prior + jobs
        self.assertEqual(len(set(all_jobs)), 90)
        self.assertEqual([j[3] for j in all_jobs], sorted(j[3] for j in all_jobs))
        for seed in SEEDS:
            for adapter in TAGS:
                for method in METHODS:
                    checkpoints = [
                        v
                        for s, a, m, v in all_jobs
                        if (s, a, m) == (seed, adapter, method)
                    ]
                    self.assertEqual(checkpoints, list(GATES))
        self.assertTrue(all(n % 10 == 0 for n in GATES))
        self.assertEqual(Counter(j[2] for j in jobs), dict.fromkeys(METHODS, 29))

    def test_balanced_reporting(self):
        rows = [
            {"seed": seed, "method": method, "adapter": adapter, "targets": n}
            for seed in SEEDS
            for method in (*METHODS, "uld_ordinal")
            for adapter in TAGS
            for n in (101120, 500480)
        ]
        self.assertEqual(len(group(rows, 500480, "lora")), 9)
        subset = [r for r in rows if (r["method"], r["seed"]) != ("alm", 307)]
        self.assertEqual(len(group(subset, 500480, "fixed")), 8)

    def test_export_filters_private_fields(self):
        values = {"top1": 4, "top5": 10, "nll": 8, "bpb": 2}
        row = {
            "method": "ce",
            "targets": 500480,
            "update_s": 123,
            "at": "2026-12-17T10:20:00+05:30",
            "macro": dict(values, positions=60960, modal_pct=10, distinct=300),
            "langs": {lang: dict(values, text="OMIT") for lang in LANGS},
            "payload": "OMIT",
        }

        def check():
            return clean(row, 101, "lora", "ce", 500480)

        self.assertNotIn("OMIT", json.dumps(check()))
        row["macro"]["nll"] = float("nan")
        with self.assertRaises(ValueError):
            check()
        row["macro"]["nll"] = 8
        row["langs"]["hi"]["top5"] = 12
        with self.assertRaises(ValueError):
            check()
        row["langs"].pop("hi")
        with self.assertRaises(ValueError):
            check()

    def test_public_intervals_require_paired_scores(self):
        data = json.loads(Path("docs/results.json").read_bytes())
        intervals = data["doc95"]
        paired = set()
        for record in intervals:
            self.assertEqual(set(record), {"targets", "adapter", "minus_ce"})
            key = record["targets"], record["adapter"]
            self.assertNotIn(key, paired)
            paired.add(key)
            self.assertEqual(len(group(data["rows"], *key)), 9)
            self.assertEqual(set(record["minus_ce"]), {"alm", "uld_prefix"})
            for metrics in record["minus_ce"].values():
                self.assertEqual(set(metrics), {"top1", "top5", "nll"})
                for lo, hi in metrics.values():
                    self.assertTrue(-100 <= lo <= hi <= 100)
        self.assertIn((2501120, "lora"), paired)
        for budget in (500480, 1000960):
            for adapter in TAGS:
                self.assertIn((budget, adapter), paired)

    def test_public_snapshot(self):
        data = json.loads(Path("docs/results.json").read_bytes())
        self.assertEqual(data["schema"], 1)
        self.assertEqual(data["updated"], max(r["at"] for r in data["rows"]))
        keys = set()
        for row in data["rows"]:
            key = tuple(row[x] for x in ("seed", "adapter", "method", "targets"))
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertEqual(set(row["langs"]), set(LANGS))
            self.assertIn(row["method"], (*METHODS, "uld_ordinal"))
            self.assertEqual(
                set(row),
                {
                    "seed",
                    "adapter",
                    "method",
                    "targets",
                    "at",
                    "ce",
                    "seconds",
                    "modal",
                    "distinct",
                    "macro",
                    "langs",
                },
            )
            for score in [row["macro"], *row["langs"].values()]:
                self.assertEqual(set(score), {"top1", "top5", "nll", "bpb"})
                self.assertTrue(0 <= score["top1"] <= score["top5"] <= 100)
            if row["method"] == "uld_ordinal":
                self.assertEqual(row["seed"], 101)
                self.assertLess(row["ce"], row["targets"])
            else:
                self.assertEqual(row["ce"], row["targets"])
        for method in ("ce", "alm"):
            self.assertIn((101, "lora", method, 500480), keys)
