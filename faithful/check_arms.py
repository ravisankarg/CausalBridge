"""Full-vocabulary, real-passage update checks before the implementation controls."""

import gc
import json

import torch

from bridge.data import SW, Corpus
from bridge.engine import Engine, exclusive, step
from bridge.model import table
from ranked.loss import ULD

from .common import OUT, now, report, setup, teacher
from .train_release import NeMo, tokenkit, uld


def one(method):
    c = Corpus(101)
    if method == "alm":
        e = Engine(c, "alm")
        compute = tokenkit
    elif method == "uld":
        e = ULD(c, "uld_ordinal")
        compute = uld
    else:
        e = Engine(c, "ce")
        e.teacher = teacher()
        compute = NeMo(c)
    torch.cuda.reset_peak_memory_stats()
    scores = []
    for rec in c.train[:5]:
        loss, _, _ = compute(e, rec)
        scores.append(loss.detach())
        (loss / 5).backward()
    norm = step(e.student, e.opt, 1)
    assert norm.isfinite() and norm > 0 and torch.equal(e.e, table(SW))
    assert all(p.grad is None for p in e.teacher.parameters())
    return {
        "objective": float(torch.stack(scores).mean()),
        "grad_norm": float(norm),
        "peak": torch.cuda.max_memory_allocated(),
    }


if __name__ == "__main__":
    with exclusive():
        setup()
        assert len(json.loads((OUT / "checks-alm.json").read_bytes())["cases"]) == 16
        values = {}
        for method in ["alm", "uld", "nemo"]:
            values[method] = one(method)
            print(method, values[method])
            gc.collect()
            torch.cuda.empty_cache()
        report(OUT / "checks-arms.json", {"at": now(), "checks": values})
