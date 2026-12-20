"""Versioned local GPU run utilities."""

import datetime
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from bridge.data import SW, TE, fingerprint, sha
from bridge.model import DEVICE, table
from bridge.run import atomic, now, powered, report
from campaign.plan import digest, roster

OUT = Path("local-runs/papers-03")
END = datetime.datetime.fromisoformat("2026-12-19T18:00:00+05:30").timestamp()
stopping = False


def stop(*_):
    global stopping
    stopping = True


def setup():
    torch.set_num_threads(1)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if not torch.cuda.is_available() or "RTX 3050" not in torch.cuda.get_device_name(0):
        raise RuntimeError("local RTX 3050 required")
    OUT.mkdir(exist_ok=True, parents=True)
    guard()


class Cutoff(Exception):
    pass


def guard(margin=55, thermal=False):
    while True:
        if stopping or time.time() + margin >= END:
            raise Cutoff()
        if shutil.disk_usage(OUT).free < 5_000_000_000:
            raise RuntimeError("low storage")
        if powered():
            if not thermal:
                return
            temp = int(
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=temperature.gpu",
                        "-i",
                        "0",
                        "--format=csv,noheader,nounits",
                    ]
                )
            )
            if temp < 86:
                return
        print(now(), "waiting for power or cooling", flush=True)
        time.sleep(10)


def teacher():
    model = (
        AutoModelForCausalLM.from_pretrained(
            TE, dtype=torch.bfloat16, local_files_only=True
        )
        .to(DEVICE)
        .eval()
        .requires_grad_(False)
    )
    assert all(p.is_cuda and not p.requires_grad for p in model.parameters())
    return model


def identity(c, seed, files):
    rows = roster(seed)
    assert c.train == rows[: len(c.train)]
    assert not {r[1] for r in rows}.intersection(
        r[1] for g in c.dev.values() for r in g
    )
    c.train = rows
    inputs = fingerprint()
    for f in files + ["campaign/plan.py"]:
        inputs[f] = sha(Path(f))
    return {
        "seed": seed,
        "files": inputs,
        "order": digest(rows),
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def load(path):
    return torch.load(path, map_location=DEVICE, weights_only=True)


def save(path, e, meta, cursor, clock, **extra):
    state = dict(
        id=meta,
        cursor=cursor,
        model=e.student.state_dict(),
        opt=e.opt.state_dict(),
        rng=torch.cuda.get_rng_state().tolist(),
        update_s=clock,
        **extra,
    )
    atomic(path, lambda f: torch.save(state, f))


def restore(path, e, meta):
    state = load(path)
    assert state["id"] == meta
    e.student.load_state_dict(state["model"])
    e.opt.load_state_dict(state["opt"])
    torch.cuda.set_rng_state(torch.tensor(state["rng"], dtype=torch.uint8))
    return state


def evaluate(base, path, e, meta, count, clock, **extra):
    guard(90, True)
    pin = OUT / (base + ".pt")
    if not pin.exists():
        os.link(path, pin)
    elif not os.path.samefile(path, pin):
        raise RuntimeError("previous milestone conflict")
    dest = OUT / (base + ".dev.json")
    if dest.exists():
        assert json.loads(dest.read_text())["id"] == meta
        return
    metrics = e.evaluate()
    assert torch.equal(e.e, table(SW))
    report(
        dest, dict(id=meta, cursor=count, at=now(), update_s=clock, **metrics, **extra)
    )
    print(now(), base, clock, metrics["macro"], flush=True)
