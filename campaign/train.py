"""Sequential learning curves, hard wall-clock deadline and checkpointed continuation."""

import argparse
import datetime as dt
import gc
import json
import os
import shutil
import signal
import subprocess
import time
import traceback
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from bridge.data import SW, Corpus, fingerprint, sha
from bridge.engine import ACCUM, Engine, exclusive, optimizer
from bridge.model import DEVICE, Decoder, table
from bridge.run import atomic, now, powered, report
from ranked.loss import ULD

from .paired import analyze
from .plan import (
    FIRST,
    GATES,
    PREFIX_END,
    ROOT,
    SECOND,
    SEEDS,
    digest,
    inherited,
    plan,
    roster,
    tag,
)

stop = False


def interrupt(*_):
    global stop
    stop = True


class Frozen(nn.Module):
    """No adapter parameters. The same read-only table is used on both paths."""

    def __init__(self, base):
        super().__init__()
        self.register_buffer("base", base, persistent=False)

    def lookup(self, tokens):
        return F.embedding(tokens, self.base).float()

    def logits(self, h):
        return F.linear(h, self.base)


def load(path):
    return json.loads(path.read_text())


def identify():
    ref = load(FIRST / "manifest.json")
    expected = load(SECOND / "manifest.json")
    assert ref == expected["reference"] and ref["files"] == fingerprint()
    assert (
        ref["gpu"] == torch.cuda.get_device_name(0)
        and ref["torch"] == str(torch.__version__)
        and ref["cuda"] == torch.version.cuda
    )
    assert {p.name: sha(p) for p in Path("ranked").glob("*.py")} == expected["ranked"]
    pins = {
        p: h
        for h, p in (
            l.split() for l in Path("evidence/inputs.sha256").read_text().splitlines()
        )
    }
    inputs = {
        f"direct/{g // 10}.json": sha(Path("direct") / f"{g // 10}.json") for g in GATES
    }
    assert all(d == pins[k] for k, d in inputs.items())
    orders = {}
    for seed in SEEDS:
        rows = roster(seed)
        if seed == 101:
            assert digest(rows[:PREFIX_END]) == ref["order"]
        orders[str(seed)] = digest(rows)
    return {
        "source": {p.name: sha(p) for p in Path("campaign").glob("*.py")},
        "baseline": ref,
        "ranked": expected["ranked"],
        "orders": orders,
        "tranches": inputs,
    }


def health():
    if shutil.disk_usage(ROOT).free < 5_000_000_000:
        raise RuntimeError("Storage guard below 5 GB")
    return powered()


def temperature():
    value = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=8,
        text=True,
    )
    return int(value.strip())


def ready(deadline):
    while not stop and time.time() < deadline:
        if health() and temperature() < 86:
            return True
        print(now(), "waiting for mains or GPU cooling", flush=True)
        time.sleep(10)
    return False


def engine(c, seed, adapter, method):
    e = ULD(c, method) if method == "uld_prefix" else Engine(c, method, seed)
    if method == "uld_prefix" and seed != 101:
        e.student = Decoder(e.e, seed)
    if adapter == "fixed":
        e.student.words = Frozen(e.e)
    e.opt = optimizer(e.student)
    assert sum(p.numel() for p in e.student.parameters()) == (
        21243264 if adapter == "fixed" else 23246352
    )
    assert all(p.is_cuda for p in e.student.parameters()) and not e.e.requires_grad
    assert e.student.words.base.data_ptr() == e.e.data_ptr()
    return e


def train_one(meta, deadline, seed, adapter, method, end):
    name = tag(seed, adapter, method)
    identity = {"manifest": meta, "name": name}
    marker = ROOT / f"{name}-{end * 128}.dev.json"
    if marker.exists():
        assert load(marker)["id"] == identity
        return
    if not ready(deadline):
        return
    c = Corpus(seed)
    seq = roster(seed)
    assert c.train == seq[:PREFIX_END] and digest(seq) == meta["orders"][str(seed)]
    dev = {d for group in c.dev.values() for _, d in group}
    assert all(d not in dev for _, d in seq)
    c.train = seq
    e = engine(c, seed, adapter, method)
    ck = ROOT / f"{name}.pt"
    gate = ROOT / f"{name}-{end * 128}.pt"
    counts = torch.zeros(2, dtype=torch.float64, device=DEVICE)
    cursor = 0
    elapsed = 0.0

    def restore(obj):
        e.student.load_state_dict(obj["model"], strict=True)
        e.opt.load_state_dict(obj["opt"])
        torch.cuda.set_rng_state(torch.tensor(obj["rng"], dtype=torch.uint8))
        return obj["cursor"], obj["update_s"]

    if ck.exists():
        state = torch.load(ck, weights_only=True, map_location=DEVICE)
        assert state["id"] == identity
        cursor, elapsed = restore(state)
        counts = state["counts"]
        del state
    elif seed == 101 and adapter == "lora":
        # Exact 500k predecessor with Adam moments. Never mutate its files.
        directory = inherited(method)
        state = torch.load(
            directory / f"{method}-500480.pt", weights_only=True, map_location=DEVICE
        )
        ref = load(directory / f"{method}-500480.dev.json")
        assert state["method"] == method and state["id"] == ref["id"] == load(
            directory / "manifest.json"
        )
        cursor, elapsed = restore(state)
        assert cursor == PREFIX_END and elapsed == ref["update_s"]
        counts[0] = ref.get("ce_targets", cursor * 128)
        counts[1] = ref.get("kd_positions", 0)
        if method == "alm":
            counts[1] = (state["sum"][2] * ACCUM).round()
        del state
        assert e.evaluate()["langs"] == ref["langs"]
        print(now(), "verified inherited replay", method, flush=True)
    else:
        assert end == GATES[0]
        # Decoder and order depend on seed. Confirm identical initial scores
        # across every recipe within this seed, including fixed-table variants.
        initial = ROOT / f"initial-{seed}.json"
        check = e.evaluate(limit=48 if seed == 101 else 2)["langs"]
        if seed == 101:
            assert check == load(FIRST / "ce-0.dev.json")["langs"]
        if initial.exists():
            assert check == load(initial)
        else:
            report(initial, check)
    assert cursor <= end and cursor % ACCUM == 0
    print(now(), "start", name, cursor * 128, "->", end * 128, flush=True)

    def save():
        state = {
            "id": identity,
            "model": e.student.state_dict(),
            "opt": e.opt.state_dict(),
            "cursor": cursor,
            "counts": counts,
            "update_s": elapsed,
            "rng": torch.cuda.get_rng_state().tolist(),
        }
        atomic(ck, lambda f: torch.save(state, f))

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tick = time.monotonic()
    while cursor < end:
        if stop or time.time() >= deadline:
            torch.cuda.synchronize()
            elapsed += time.monotonic() - tick
            save()
            return
        stat = e.update(cursor)
        cursor += ACCUM
        step = cursor // ACCUM
        if method == "uld_prefix":
            counts += (stat[3:5] * ACCUM).round()
        else:
            counts[0] += 128 * ACCUM
            if method == "alm":
                counts[1] += (stat[2] * ACCUM).round()
        if (
            step % 20
            and step != 1
            and cursor != end
            and not stop
            and time.time() < deadline
        ):
            continue
        torch.cuda.synchronize()
        elapsed += time.monotonic() - tick
        hot = temperature() >= 86
        pause = not health() or hot or stop or time.time() >= deadline
        save_now = pause or step % 100 == 0 or cursor == end or step == 1
        if save_now:
            save()
        row = {
            "at": now(),
            "seed": seed,
            "method": method,
            "adapter": adapter,
            "targets": cursor * 128,
            "goal": end * 128,
            "updates": step,
            "update_s": elapsed,
            "targets_per_sec": cursor * 128 / elapsed,
            "saved": save_now,
            "last_batch_ce": stat[0].item(),
            "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
        }
        report(ROOT / "status.json", row)
        print(json.dumps(row), flush=True)
        if pause and not ready(deadline):
            return
        tick = time.monotonic()
    if stop or time.time() >= deadline:
        return
    if not gate.exists():
        os.link(ck, gate)
    assert gate.samefile(ck)
    obj = torch.load(gate, weights_only=True, map_location=DEVICE)
    assert obj["id"] == identity and restore(obj) == (end, elapsed)
    del obj
    metrics = e.evaluate()
    assert int(counts[0]) == end * 128 and torch.equal(e.e, table(SW))
    result = {
        "id": identity,
        "method": method,
        "adapter": adapter,
        "seed": seed,
        "targets": end * 128,
        "ce_targets": int(counts[0]),
        "kd_positions": int(counts[1]),
        "update_s": elapsed,
        "at": now(),
        **metrics,
    }
    report(marker, result)
    print(now(), "dev", name, end * 128, metrics["macro"], flush=True)
    c.file.close()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--until",
        required=True,
        help="absolute ISO 8601 local deadline with UTC offset",
    )
    args = cli.parse_args()
    dt_end = dt.datetime.fromisoformat(args.until)
    if dt_end.tzinfo is None:
        raise ValueError("UTC offset required")
    deadline = dt_end.timestamp() - 35
    if time.time() >= deadline:
        return
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert (SECOND / "complete.json").exists()
    with exclusive():
        meta = identify()
        file = ROOT / "manifest.json"
        if file.exists():
            assert load(file) == meta
        else:
            report(file, meta)
        tasks = list(plan())
        for i, task in enumerate(tasks):
            if stop or time.time() >= deadline:
                break
            train_one(meta, deadline, *task)
            gc.collect()
            torch.cuda.empty_cache()
            last = (
                i + 1 == len(tasks)
                or tasks[i + 1][3] != task[3]
                or tasks[i + 1][1] != task[1]
            )
            if last and not stop and time.time() + 90 < deadline:
                # A secondary replay must never replace or invalidate a training gate.
                try:
                    analyze(
                        task[3] * 128,
                        task[1],
                        meta,
                        deadline,
                        lambda: stop,
                        engine,
                        load,
                        report,
                        powered,
                        temperature,
                    )
                except Exception:  # noqa: BLE001 - keep training on secondary analysis errors
                    print(
                        now(),
                        "Secondary diagnostics failed",
                        task[1],
                        task[3],
                        flush=True,
                    )
                    traceback.print_exc()
                gc.collect()
                torch.cuda.empty_cache()
        report(
            ROOT / "stopped.json",
            {"at": now(), "deadline": args.until, "interrupted": stop},
        )


if __name__ == "__main__":
    main()
