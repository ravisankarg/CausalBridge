"""Bounded ALM discovery run and paired control. No test evaluation or auto-extension."""

import datetime
import gc
import json
import os
import shutil
import signal
import time
from pathlib import Path

import torch

from .data import MILESTONES, SW, Corpus, fingerprint
from .engine import ACCUM, SEED, Engine, exclusive
from .model import DEVICE, table

DEST = Path("local-runs/shared-01")
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def powered():
    return any(
        p.read_text().strip() == "Mains"
        and (p.parent / "online").read_text().strip() == "1"
        for p in Path("/sys/class/power_supply").glob("*/type")
    )


def guards():
    if shutil.disk_usage(DEST).free < 2_000_000_000:
        raise RuntimeError("Low disk space")
    if not powered():
        raise RuntimeError("AC disconnected, restore power before continuing")


def atomic(path, save):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        save(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def report(path, row):
    payload = json.dumps(row, allow_nan=False, indent=2).encode()
    atomic(path, lambda f: f.write(payload))


def evaluate(e, base, method, count, clock):
    target = DEST / f"{method}-{count * 128}.dev.json"
    if target.exists():
        prev = json.loads(target.read_bytes())
        assert prev["id"] == base
        return
    print(now(), "evaluating", method, count * 128, flush=True)
    metrics = e.evaluate()
    assert torch.equal(e.e, table(SW))
    value = {
        "id": base,
        "method": method,
        "targets": count * 128,
        "update_s": clock,
        "at": now(),
        **metrics,
    }
    if method == "ce" and count == 0:
        start = json.loads((DEST / "alm-0.dev.json").read_bytes())
        if start["langs"] != metrics["langs"]:
            raise RuntimeError("Unpaired initial predictions")
    report(target, value)
    print(now(), "dev", method, count * 128, metrics["macro"], flush=True)


def run(c, base, method):
    ck = DEST / f"{method}.pt"
    guards()
    e = Engine(c, method)
    torch.cuda.reset_peak_memory_stats()

    def restore():
        obj = torch.load(ck, weights_only=True, map_location=DEVICE)
        assert obj["id"] == base and obj["method"] == method
        e.student.load_state_dict(obj["model"])
        e.opt.load_state_dict(obj["opt"])
        torch.cuda.set_rng_state(torch.tensor(obj["rng"], dtype=torch.uint8))
        return obj["cursor"], obj["update_s"], obj["sum"]

    count, clock, totals = (
        restore()
        if ck.exists()
        else (0, 0.0, torch.zeros(7, device=DEVICE, dtype=torch.float64))
    )
    assert count % ACCUM == 0 and count <= MILESTONES[-1]
    print(now(), method, "committed targets at start", count * 128, flush=True)
    if count == 0:
        evaluate(e, base, method, 0, 0.0)
    for end in MILESTONES:
        if count > end:
            assert (DEST / f"{method}-{end * 128}.dev.json").exists()
            continue
        guards()
        torch.cuda.synchronize()
        previous = time.monotonic()
        while count < end:
            stats = e.update(count)
            totals += stats.double()
            count += ACCUM
            up = count // ACCUM
            if up % 10 == 0 or up == 1 or STOP or count == end or not powered():
                torch.cuda.synchronize()
                clock += time.monotonic() - previous
                save = up % 50 == 0 or up == 1 or count == end or STOP or not powered()
                if save:
                    state = {
                        "id": base,
                        "method": method,
                        "model": e.student.state_dict(),
                        "opt": e.opt.state_dict(),
                        "cursor": count,
                        "update_s": clock,
                        "sum": totals,
                        "rng": torch.cuda.get_rng_state().tolist(),
                    }
                    atomic(ck, lambda f: torch.save(state, f))
                    del state
                row = {
                    "at": now(),
                    "method": method,
                    "seed": SEED,
                    "targets": count * 128,
                    "updates": up,
                    "update_s": clock,
                    "targets_per_sec": count * 128 / clock,
                    "saved": save,
                    "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
                    "means": dict(
                        zip(
                            [
                                "ce",
                                "kd",
                                "spans_per_doc",
                                "ce_grad",
                                "kd_grad",
                                "kd_weight",
                                "preclip",
                            ],
                            (totals / up).tolist(),
                            strict=True,
                        )
                    ),
                }
                report(DEST / "status.json", row)
                print(json.dumps(row), flush=True)
                if STOP:
                    return
                guards()
                previous = time.monotonic()
        gate = DEST / f"{method}-{end * 128}.pt"
        if not gate.exists():
            os.link(ck, gate)
        assert gate.samefile(ck)
        # Read back the just-saved checkpoint before scoring. Later saves
        # replace the rolling inode and leave the milestone hard link intact.
        count, clock, totals = restore()
        assert count == end
        evaluate(e, base, method, count, clock)
        if STOP:
            return


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with exclusive():
        guards()
        c = Corpus(SEED)
        base = {
            "files": fingerprint(),
            "order": c.order,
            "seed": SEED,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        }
        meta = DEST / "manifest.json"
        if meta.exists():
            if json.loads(meta.read_bytes()) != base:
                raise RuntimeError("Refusing to mix changed versions or examples")
        else:
            report(meta, base)
        for method in ("alm", "ce"):
            run(c, base, method)
            gc.collect()
            torch.cuda.empty_cache()
            if STOP:
                return
        report(
            DEST / "complete.json",
            {
                "at": now(),
                "methods": ["alm", "ce"],
                "targets_each": MILESTONES[-1] * 128,
            },
        )
        print(now(), "paired screen complete", flush=True)


if __name__ == "__main__":
    main()
