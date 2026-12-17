"""Sequential, CUDA-only paper ULD diagnostic and aligned ablation."""

import gc
import json
import os
import shutil
import signal
import time
from pathlib import Path

import torch

from bridge.data import MILESTONES, SW, Corpus, fingerprint, sha
from bridge.engine import ACCUM, SEED, exclusive
from bridge.model import DEVICE, table
from bridge.run import atomic, now, powered, report

from .loss import COEFFICIENT, METHODS, ULD

SOURCE = Path("local-runs/shared-01")
OUT = Path("local-runs/uld-01")
stop = False


def interrupt(*_):
    global stop
    stop = True


def guard():
    if not powered() or shutil.disk_usage(OUT).free < 2_000_000_000:
        raise RuntimeError("Needs AC power and at least 2 GB free")


def verify(c):
    ref = json.loads((SOURCE / "manifest.json").read_text())
    pair = {
        "files": fingerprint(),
        "order": c.order,
        "seed": SEED,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }
    if pair != ref:
        raise RuntimeError("Changed training reference")
    audit = json.loads((OUT / "audit.json").read_text())
    if audit["order"] != c.order:
        raise RuntimeError("Order differs from prefix audit")
    base = {
        "reference": ref,
        "ranked": {p.name: sha(p) for p in Path("ranked").glob("*.py")},
        "audit": audit,
        "coefficient": COEFFICIENT,
    }
    path = OUT / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != base:
            raise RuntimeError("Changed ULD run, use new output directory")
    else:
        report(path, base)
    return base


def evaluate(e, base, count, elapsed, ce, kd):
    name = OUT / f"{e.method}-{count * 128}.dev.json"
    if name.exists():
        old = json.loads(name.read_text())
        assert old["id"] == base and (old["ce_targets"], old["kd_positions"]) == (
            ce,
            kd,
        )
        return
    result = e.evaluate()
    ref = json.loads((SOURCE / f"ce-{count * 128}.dev.json").read_text())
    assert base["reference"] == ref["id"]
    if count == 0 and result["langs"] != ref["langs"]:
        raise RuntimeError("Step-zero student differs from CE")
    assert torch.equal(e.e, table(SW))
    data = {
        "id": base,
        "at": now(),
        "method": e.method,
        "targets": count * 128,
        "ce_targets": ce,
        "kd_positions": kd,
        "update_s": elapsed,
        **result,
    }
    report(name, data)
    print(now(), e.method, count * 128, "dev", result["macro"], flush=True)


def run(c, base, method):
    guard()
    e = ULD(c, method)
    torch.cuda.reset_peak_memory_stats()
    path = OUT / f"{method}.pt"

    def restore():
        obj = torch.load(path, weights_only=True, map_location=DEVICE)
        assert obj["id"] == base and obj["method"] == method
        e.student.load_state_dict(obj["model"])
        e.opt.load_state_dict(obj["opt"])
        torch.cuda.set_rng_state(torch.tensor(obj["rng"], dtype=torch.uint8))
        return obj["cursor"], obj["update_s"], obj["totals"]

    cursor, elapsed, totals = (
        restore()
        if path.exists()
        else (0, 0.0, torch.zeros(6, dtype=torch.float64, device=DEVICE))
    )
    print(now(), method, "restored targets", cursor * 128, flush=True)
    if cursor == 0:
        evaluate(e, base, 0, 0.0, 0, 0)
    for end in MILESTONES:
        if cursor > end:
            assert (OUT / f"{method}-{end * 128}.dev.json").exists()
            continue
        guard()
        torch.cuda.synchronize()
        tick = time.monotonic()
        while cursor < end:
            stats = e.update(cursor)
            # Means from the five documents. Restore the exact integral counts.
            totals[:3] += stats[:3].double()
            totals[3:5] += (stats[3:5] * ACCUM).round().double()
            totals[5] += stats[5].double()
            cursor += ACCUM
            step = cursor // ACCUM
            if not (
                step == 1 or step % 10 == 0 or stop or cursor == end or not powered()
            ):
                continue
            torch.cuda.synchronize()
            elapsed += time.monotonic() - tick
            tick_save = (
                step == 1 or step % 50 == 0 or cursor == end or stop or not powered()
            )
            if tick_save:
                state = {
                    "id": base,
                    "method": method,
                    "model": e.student.state_dict(),
                    "opt": e.opt.state_dict(),
                    "cursor": cursor,
                    "totals": totals,
                    "update_s": elapsed,
                    "rng": torch.cuda.get_rng_state().tolist(),
                }
                atomic(path, lambda f, obj=state: torch.save(obj, f))
                del state
            ce, kd, total, nce, nkd, grad = totals.tolist()
            status = {
                "at": now(),
                "method": method,
                "seed": SEED,
                "updates": step,
                "targets": cursor * 128,
                "ce_targets": int(nce),
                "kd_positions": int(nkd),
                "update_s": elapsed,
                "targets_per_sec": 128 * cursor / elapsed,
                "saved": tick_save,
                "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
                "means": {
                    "ce": ce / step,
                    "kd": kd / step,
                    "loss": total / step,
                    "preclip": grad / step,
                },
            }
            report(OUT / "status.json", status)
            print(json.dumps(status), flush=True)
            if stop:
                return
            guard()
            tick = time.monotonic()
        gate = OUT / f"{method}-{end * 128}.pt"
        if not gate.exists():
            os.link(path, gate)
        assert gate.samefile(path)
        cursor, elapsed, totals = restore()
        assert cursor == end
        ce, kd = map(int, totals[3:5].tolist())
        if end == MILESTONES[-1]:
            counts = base["audit"]["counts"]
            assert ce == counts[method + "_ce"] and kd == counts[method + "_kd"]
        evaluate(e, base, cursor, elapsed, ce, kd)
        if stop:
            return


def main():
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    with exclusive():
        guard()
        c = Corpus(SEED)
        base = verify(c)
        for method in METHODS:
            run(c, base, method)
            gc.collect()
            torch.cuda.empty_cache()
            if stop:
                return
        report(
            OUT / "complete.json",
            {"at": now(), "methods": METHODS, "targets_each": MILESTONES[-1] * 128},
        )
        print(now(), "ULD screen complete", flush=True)


if __name__ == "__main__":
    main()
