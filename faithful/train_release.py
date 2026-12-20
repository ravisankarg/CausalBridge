"""Author implementation controls, isolated changes, seed 101."""

import argparse
import json
import time

import torch

from bridge.data import Corpus
from bridge.engine import ACCUM, Engine, amp, exclusive, ids, step
from bridge.run import now, report
from ranked.loss import COEFFICIENT, TILE, ULD, ce_terms, rank_l1

from .alm_release import objective as tokenkit
from .common import (
    OUT,
    Cutoff,
    evaluate,
    guard,
    identity,
    restore,
    save,
    setup,
    teacher,
)
from .nemo import NeMo
from .train_x import control


def uld(e, rec):
    x, y, *_ = e.corpus.row(rec)
    x, y = ids(x), ids(y)
    n = min(len(x), len(y)) - 1
    with torch.no_grad(), amp():
        h = e.teacher.model(y[None, :-1], use_cache=False).last_hidden_state[0]
    with amp():
        z = e.student.words.logits(e.student(x))
    full_ce = ce_terms(z, x[1:]).mean()
    terms = []
    for i in range(0, n, TILE):
        stop = min(n, i + TILE)
        with torch.no_grad(), amp():
            t = e.teacher.lm_head(h[i:stop])
        terms.append(rank_l1(z[i:stop], t))
    return full_ce + COEFFICIENT * torch.cat(terms).mean(), n, n


def run(method, end):
    assert (OUT / f"checks-{method if method != 'nemo' else 'release'}.json").exists()
    if method == "alm":
        assert len(json.loads((OUT / "checks-alm.json").read_bytes())["cases"]) == 16
    seed = 101
    c = Corpus(seed)
    meta = identity(
        c,
        seed,
        [
            "faithful/common.py",
            "faithful/train_release.py",
            "faithful/alm_release.py",
            "faithful/nemo.py",
            "faithful/check_release.py",
            "faithful/alignment.py",
            "faithful/xtoken.py",
            "faithful/reference.py",
            "faithful/reference_old.py",
            "faithful/train_x.py",
            "ranked/loss.py",
        ],
    )
    meta["method"] = method + "_release"
    if method == "uld":
        e = ULD(c, "uld_ordinal")
        objective = uld
    elif method == "alm":
        e = Engine(c, "alm", seed)
        objective = tokenkit
    else:
        e = Engine(c, "ce", seed)
        e.teacher = teacher()
        objective = NeMo(c)
    name = f"101-{method}-release"
    path = OUT / (name + ".pt")
    count, clock, pairs = 0, 0.0, 0
    effective = 0
    if path.exists():
        state = restore(path, e, meta)
        count, clock, pairs = state["cursor"], state["update_s"], state["pairs"]
        effective = state["effective"]
        del state
    for gate in (790, 3910):
        if count > gate or gate > end:
            continue
        while count < gate:
            try:
                guard(70, count % 100 == 0)
            except Cutoff:
                if count and not (OUT / f"{name}-{count * 128}.pt").exists():
                    save(path, e, meta, count, clock, pairs=pairs, effective=effective)
                raise
            torch.cuda.synchronize()
            tick = time.monotonic()
            for r in c.train[count : count + ACCUM]:
                loss, n, m = objective(e, r)
                (loss / ACCUM).backward()
                pairs += n
                effective += m
            step(e.student, e.opt, count // ACCUM + 1)
            torch.cuda.synchronize()
            clock += time.monotonic() - tick
            count += ACCUM
            if count % 250 == 0 or count in (5, gate):
                save(path, e, meta, count, clock, pairs=pairs, effective=effective)
                report(
                    OUT / (name + ".status.json"),
                    {
                        "at": now(),
                        "targets": count * 128,
                        "pairs": pairs,
                        "update_s": clock,
                    },
                )
                print(now(), name, count * 128, pairs, clock, flush=True)
        assert restore(path, e, meta)["cursor"] == count
        evaluate(
            f"{name}-{count * 128}",
            path,
            e,
            meta,
            count,
            clock,
            effective=effective,
            pairs=pairs,
            control=control(seed, count, meta),
            diagnostic_only=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["uld", "alm", "nemo"])
    parser.add_argument("end", type=int, choices=[790, 3910])
    args = parser.parse_args()
    with exclusive():
        setup()
        try:
            run(args.method, args.end)
        except Cutoff:
            raise SystemExit(75)
