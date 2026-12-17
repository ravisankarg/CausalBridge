"""Paired comparisons at whole ten-language cycles. No test-data readers."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path("local-runs/day-01")
FIRST = Path("local-runs/shared-01")
SECOND = Path("local-runs/uld-01")
METHODS = ("ce", "alm", "uld_prefix")
SEEDS = (101, 211, 307)
GATES = (3910, 7820, 19540, 39070, 78130)
TAGS = ("lora", "fixed")
PREFIX_END = 3910
LANGS = ["en", "es", "hi", "ta", "ar", "ja", "ko", "kn", "te", "zh"]


def plan():
    # Complete the three-seed screen before extensions. Rotate method order.
    for g, adapter in [
        (0, "lora"),
        (0, "fixed"),
        (1, "lora"),
        (1, "fixed"),
        (2, "lora"),
        (2, "fixed"),
        (3, "lora"),
        (3, "fixed"),
        (4, "lora"),
        (4, "fixed"),
    ]:
        for k, seed in enumerate(SEEDS):
            if adapter == "lora" and seed == 101 and g == 0:
                continue
            for method in METHODS[k:] + METHODS[:k]:
                yield seed, adapter, method, GATES[g]


def roster(seed):
    rows = []
    for n in [79] + [v // 10 for v in GATES]:
        raw = (Path("direct") / f"{n}.json").read_bytes()
        groups = json.loads(raw)
        assert set(groups) == set(LANGS)
        rng = random.Random((seed << 20) + n)
        for group in groups.values():
            rng.shuffle(group)
        for k in range(len(groups[LANGS[0]])):
            for lang in rng.sample(LANGS, len(LANGS)):
                rows.append(groups[lang][k])
        assert len(rows) == n * 10
    assert len({d for _, d in rows}) == len(rows)
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def inherited(method):
    return SECOND if method == "uld_prefix" else FIRST


def tag(seed, adapter, method):
    return f"{seed}-{adapter}-{method}"
