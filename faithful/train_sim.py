"""Warm SFT and paired on-policy arms, each with independent restart state."""

import argparse
import json
import math
import random
import time

import torch

from bridge.data import Corpus, sha
from bridge.engine import Engine, exclusive
from bridge.run import now, report
from campaign.plan import ROOT, SEEDS

from . import sft, simct
from .common import (
    OUT,
    Cutoff,
    evaluate,
    guard,
    identity,
    load,
    restore,
    save,
    setup,
    teacher,
)

FILES = [
    "faithful/" + name + ".py"
    for name in (
        "__init__",
        "common",
        "alignment",
        "simct",
        "sft",
        "train_sim",
        "reference",
        "check_sim",
    )
]
FIELDS = [
    "sum_kl",
    "kept",
    "sum_Z",
    "sum_original_coverage",
    "draws",
    "units",
    "noncanonical_rollouts",
    "multi_teacher",
    "multi_student",
]


def schedule(peak, i, n):
    warm = max(1, math.ceil(n * 0.05))
    if i <= warm:
        return peak * i / warm
    # Evaluate the scheduler at the beginning of the decay step. It reaches
    # zero after the final optimizer update.
    return peak * (1 + math.cos(math.pi * (i - warm - 1) / (n - warm))) / 2


def train(seed, method):
    c = Corpus(seed)
    provenance = identity(c, seed, FILES)
    assert (OUT / "checks-sim.json").exists()
    e = Engine(c, "ce", seed)
    e.teacher = teacher()
    warm = method == "sft"
    prefix = f"{seed}-opd{sft.SIZE}"
    name = prefix + "-" + method
    path = OUT / (name + ".pt")
    base = ROOT / f"{seed}-lora-ce-2501120.pt"
    ref = json.loads(base.with_suffix(".dev.json").read_text())
    assert ref["id"]["manifest"]["orders"][str(seed)] == provenance["order"]
    assert all(
        provenance["files"][k] == v
        for k, v in ref["id"]["manifest"]["baseline"]["files"].items()
    )
    provenance.update(ce=sha(base), size=sft.SIZE)
    archive = OUT / (prefix + "-targets.pt")
    if not warm:
        assert archive.exists()
    if warm and not archive.exists():
        raw = load(base)
        assert raw["id"] == ref["id"] and raw["cursor"] == 19540
        e.student.load_state_dict(raw["model"])
        del raw
        assert e.evaluate()["langs"] == ref["langs"]
        print(now(), "matched original CE-2501120 replay", flush=True)
    data, gen_time = sft.dataset(e, provenance, archive)
    steps = 2 * sft.SIZE // sft.BATCH
    assert steps * sft.BATCH == len(data) * 2
    order = []
    for epoch in range(2):
        indices = list(range(len(data)))
        random.Random(seed * 100 + epoch).shuffle(indices)
        order.extend(indices)
    start = base if warm else OUT / (prefix + f"-sft-{steps}.pt")
    anchor = ref if warm else json.loads(start.with_suffix(".dev.json").read_text())
    meta = dict(
        **provenance, method=method, targets_sha=sha(archive), anchor=sha(start)
    )
    if not warm:
        assert anchor["id"] == dict(
            **provenance,
            method="sft",
            targets_sha=meta["targets_sha"],
            anchor=provenance["ce"],
        )
    marker = OUT / (name + f"-{steps}.dev.json")
    if marker.exists():
        assert json.loads(marker.read_text())["id"] == meta
        return
    shared = None if warm else simct.overlap(c)
    peak = 2e-6 if warm else 1e-6
    e.opt = torch.optim.AdamW(
        e.student.parameters(), lr=peak, weight_decay=0.0, fused=True
    )
    fields = ["sum_ce", "labels"] if warm else FIELDS
    if path.exists():
        obj = restore(path, e, meta)
        done, seconds, totals = obj["cursor"], obj["update_s"], obj["totals"]
        del obj
    else:
        obj = load(start)
        assert obj["id"] == anchor["id"]
        e.student.load_state_dict(obj["model"])
        del obj
        torch.cuda.manual_seed(seed + 30000)
        done, seconds = 0, 0.0
        totals = torch.zeros(len(fields), dtype=torch.float64, device="cuda")
    print(now(), "start", name, done, steps, flush=True)
    for i in range(done + 1, steps + 1):
        guard(115, True)
        lr = schedule(peak, i, steps)
        e.opt.param_groups[0]["lr"] = lr
        torch.cuda.synchronize()
        tick = time.monotonic()
        stats = []
        for idx in order[(i - 1) * sft.BATCH : i * sft.BATCH]:
            guard(65)
            _, x, y = data[idx]
            if warm:
                objective, raw = sft.objective(e, x, y)
            else:
                y = simct.rollout(e.student, x)
                objective, raw = simct.objective(e, shared, x, y, method == "simct")
            (objective / sft.BATCH).backward()
            stats.append(raw)
        sums = torch.stack(stats).double().sum(0)
        assert sums.isfinite().all() and sums[1] > 0
        norm = torch.nn.utils.clip_grad_norm_(
            e.student.parameters(), 1.0, error_if_nonfinite=True
        )
        assert norm > 0
        e.opt.step()
        e.opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds += time.monotonic() - tick
        totals += sums
        save(path, e, meta, i, seconds, totals=totals)
        row = {
            "at": now(),
            "name": name,
            "step": i,
            "steps": steps,
            "lr": lr,
            "norm": float(norm),
            "generation_s": gen_time,
            "update_s": seconds,
            "fields": dict(zip(fields, totals.tolist())),
            "peak_bytes": torch.cuda.max_memory_allocated(),
        }
        report(OUT / (name + ".status.json"), row)
        print(now(), name, i, round(seconds, 2), row["fields"], flush=True)
        if i == steps // 2:
            assert restore(path, e, meta)["cursor"] == i
            evaluate(
                name + f"-{i}",
                path,
                e,
                meta,
                i,
                seconds,
                epoch=1,
                fields=row["fields"],
                generation_s=gen_time,
                control=anchor["macro"],
            )
    assert restore(path, e, meta)["cursor"] == steps
    evaluate(
        name + f"-{steps}",
        path,
        e,
        meta,
        steps,
        seconds,
        epoch=2,
        fields=dict(zip(fields, totals.tolist())),
        generation_s=gen_time,
        control=anchor["macro"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=("sft", "simple", "simct"))
    p.add_argument("seed", type=int, choices=SEEDS)
    args = p.parse_args()
    try:
        with exclusive():
            setup()
            train(args.seed, args.method)
    except Cutoff:
        print(now(), "cutoff")
        raise SystemExit(75)
