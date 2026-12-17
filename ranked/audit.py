"""Reconfirm every common input prefix and count the actual supervised positions."""

import json
from collections import Counter
from pathlib import Path

from bridge.data import Corpus
from bridge.engine import SEED
from ranked.loss import METHODS, positions


def audit(c):
    counts = Counter()
    for rec in c.train:
        x, y, ends = c.example(rec, counts)
        for method in METHODS:
            n, pairs = positions(method, len(x) - 1, len(y) - 1, ends)
            counts[method + "_ce"] += n
            counts[method + "_kd"] += len(pairs)
            assert all(0 <= i < len(x) - 1 and 0 <= j < len(y) - 1 for i, j in pairs)
        assert pairs[0] == (0, 0) and pairs[1:] == ends[:-1]
    assert counts["documents"] == 3910 and counts["uld_prefix_ce"] == 500480
    assert counts["uld_ordinal_ce"] == sum(
        counts[k] for k in ("teacher_behind", "teacher_ahead", "same", "partial")
    )
    assert counts["uld_prefix_kd"] == counts["chunks"]
    return {"seed": SEED, "order": c.order, "counts": dict(counts)}


if __name__ == "__main__":
    result = audit(Corpus(SEED))
    print(json.dumps(result, sort_keys=True))
    path = Path("local-runs/uld-01/audit.json")
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        with path.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
