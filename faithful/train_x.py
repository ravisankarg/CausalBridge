"""Single-arm X-Token transfer. Run sequentially under a CUDA lock."""

import argparse
import json
import time

import torch

from bridge.data import Corpus
from bridge.engine import ACCUM, Engine, exclusive, step
from bridge.run import now, report
from campaign.plan import FIRST, ROOT, SEEDS

from .check_x import check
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
from .xtoken import common, loss, mapping, weights

FILES = [
    "faithful/" + name + ".py"
    for name in (
        "__init__",
        "common",
        "alignment",
        "xtoken",
        "train_x",
        "reference",
        "check_x",
    )
]
FIELDS = [
    "ce",
    "kd",
    "scale",
    "zero_projection_teacher_mass",
    "chunks",
    "aligned_tokens",
    "rejected",
]


def control(seed, count, meta):
    base = FIRST / "ce" if seed == 101 and count <= 3910 else ROOT / f"{seed}-lora-ce"
    path = base.with_name(f"{base.name}-{count * 128}.dev.json")
    if not path.exists() and count == 790 and seed != 101:
        return None
    ref = json.loads(path.read_text())
    m = ref["id"]
    if "manifest" in m:
        assert (
            m["name"] == base.name
            and m["manifest"]["orders"][str(seed)] == meta["order"]
        )
        m = m["manifest"]["baseline"]
    else:
        assert m["seed"] == seed and m["order"] == Corpus(seed).order
    assert all(meta["files"][k] == v for k, v in m["files"].items())
    return ref["macro"]


def run(seed, method, end):
    c = Corpus(seed)
    meta = identity(c, seed, FILES)
    meta.update(method=method)
    name = f"{seed}-{method}"
    path = OUT / f"{name}.pt"
    if (OUT / f"{name}-{end * 128}.dev.json").exists():
        assert (
            json.loads((OUT / f"{name}-{end * 128}.dev.json").read_text())["id"] == meta
        )
        return
    if not (OUT / "checks-x.json").exists():
        check()
    guard(120, True)
    e = Engine(c, "ce", seed)
    e.teacher = teacher()
    dest, init, _ = mapping(c.st, c.tt)
    nt = e.teacher.lm_head.weight.shape[0]
    assert nt == 262144 and int(dest.max()) < nt
    part = common(dest, weights(dest, init), nt) if method == "hkl" else None
    learn = init.clone().requires_grad_(method == "pkl")
    opt = (
        torch.optim.AdamW([learn], lr=0.01, weight_decay=0, fused=True)
        if learn.requires_grad
        else None
    )
    count, clock, totals = 0, 0.0, init.new_zeros(len(FIELDS), dtype=torch.float64)

    def resume():
        state = restore(path, e, meta)
        learn.detach().copy_(state["mapping"])
        if opt:
            opt.load_state_dict(state["projection_opt"])
        return state["cursor"], state["update_s"], state["totals"]

    if path.exists():
        count, clock, totals = resume()
    else:
        initial = json.loads((ROOT / f"initial-{seed}.json").read_text())
        assert e.evaluate(48 if seed == 101 else 2)["langs"] == initial
    print(now(), "start", name, count, end, flush=True)
    assert count <= end and count % ACCUM == 0
    gates = sorted({v for v in (790, 3910, 7820, 19540) if count <= v <= end})

    def checkpoint():
        save(
            path,
            e,
            meta,
            count,
            clock,
            totals=totals,
            mapping=learn.detach(),
            projection_opt=opt.state_dict() if opt else None,
        )

    for gate in gates:
        ce = control(seed, gate, meta)

        while count < gate:
            try:
                guard(70, count % 100 == 0)
            except Cutoff:
                if count and not (OUT / f"{name}-{count * 128}.pt").exists():
                    checkpoint()
                raise
            torch.cuda.synchronize()
            start = time.monotonic()
            raw = []
            for r in c.train[count : count + ACCUM]:
                objective, metrics = loss(e, r, dest, learn, part, audit=True)
                (objective / ACCUM).backward()
                raw.append(metrics)
            if opt:
                if not torch.isfinite(learn.grad).all() or (
                    not count and not learn.grad.abs().any()
                ):
                    raise FloatingPointError("invalid projection gradient")
                opt.step()
                opt.zero_grad(set_to_none=True)
            step(e.student, e.opt, count // ACCUM + 1)
            totals += torch.stack(raw).double().sum(0)
            torch.cuda.synchronize()
            clock += time.monotonic() - start
            count += ACCUM
            if count == ACCUM or count % 100 == 0 or count == gate:
                if count % 250 == 0 or count in (ACCUM, gate):
                    checkpoint()
                row = {
                    "at": now(),
                    "name": name,
                    "targets": count * 128,
                    "update_s": clock,
                    "averages": dict(zip(FIELDS, (totals / count).tolist())),
                    "max_allocated": torch.cuda.max_memory_allocated(),
                    "changed_rows": int(
                        (weights(dest, learn.detach()) != weights(dest, init))
                        .any(-1)
                        .sum()
                    ),
                }
                report(OUT / (name + ".status.json"), row)
                print(
                    now(),
                    name,
                    count * 128,
                    round(clock, 1),
                    row["changed_rows"],
                    flush=True,
                )
        assert resume()[:2] == (count, clock)
        evaluate(
            f"{name}-{count * 128}",
            path,
            e,
            meta,
            count,
            clock,
            targets=count * 128,
            fields=dict(zip(FIELDS, (totals / count).tolist())),
            control=ce,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("pkl", "hkl", "pkl_fixed"))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("gate", type=int, choices=(790, 3910, 7820, 19540))
    args = p.parse_args()
    try:
        with exclusive():
            setup()
            run(args.seed, args.method, args.gate)
    except Cutoff:
        print(now(), "cutoff")
        raise SystemExit(75)
