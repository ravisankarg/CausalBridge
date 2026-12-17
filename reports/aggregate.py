"""Allowlisted development aggregates. No training text, private paths or model state."""

import datetime as dt
import json
import math
import statistics
from pathlib import Path

from campaign.plan import (
    FIRST,
    GATES,
    LANGS,
    METHODS,
    ROOT,
    SECOND,
    SEEDS,
    TAGS,
    plan,
    tag,
)

KEYS = ("top1", "top5", "nll", "bpb")
TINY = (101120, 500480)


def read(p):
    return json.loads(p.read_bytes())


def require(condition):
    if not condition:
        raise ValueError("Incompatible or incomplete development record")


def number(value, high):
    require(type(value) in (int, float) and 0 <= value <= high and math.isfinite(value))
    return round(value, 6)


def clean(data, seed, adapter, method, budget):
    require(data["method"] == method and data["targets"] == budget)
    require(data.get("seed", 101) == seed and data.get("adapter", "lora") == adapter)
    require(set(data["langs"]) == set(LANGS) and data["macro"]["positions"] == 60960)
    scores = {}
    for lang in LANGS:
        scores[lang] = {k: number(data["langs"][lang][k], 100) for k in KEYS}
        require(scores[lang]["top1"] <= scores[lang]["top5"])
    macro = {k: number(data["macro"][k], 100) for k in KEYS}
    for k, v in macro.items():
        require(abs(statistics.mean(x[k] for x in scores.values()) - v) < 0.000002)
    stamp = (
        dt.datetime.fromisoformat(data["at"])
        .astimezone(dt.timezone.utc)
        .isoformat(timespec="seconds")
    )
    return {
        "method": method,
        "seed": seed,
        "adapter": adapter,
        "targets": budget,
        "at": stamp,
        "ce": number(data.get("ce_targets", budget), budget),
        "seconds": number(data["update_s"], 1e6),
        "modal": number(data["macro"]["modal_pct"], 100),
        "distinct": number(data["macro"]["distinct"], 60960),
        "macro": macro,
        "langs": scores,
    }


def paired_intervals(rows, meta, adapter, budget):
    """Release only checked, aggregate bootstrap bounds for paired KD minus CE."""
    path = ROOT / f"paired-{adapter}-{budget}.json"
    if not path.is_file():
        return None
    record = read(path)
    require(
        record["manifest"] == meta
        and record["targets"] == budget
        and record["adapter"] == adapter
        and record["seeds"] == list(SEEDS)
        and record["replicates"] == 2000
        and record["resample_seed"] == 12317
    )
    matched = {
        (r["seed"], r["method"]): r["macro"]
        for r in rows
        if r["targets"] == budget and r["adapter"] == adapter and r["method"] in METHODS
    }
    require(set(matched) == {(s, m) for s in SEEDS for m in METHODS})
    bounds = {}
    for method in METHODS:
        if method == "ce":
            continue
        bounds[method] = {}
        for metric, source in (
            ("top1", "top1_pp"),
            ("top5", "top5_pp"),
            ("nll", "nll"),
        ):
            paired = record["scores"][method + "_minus_ce"][source]
            observed = [
                matched[s, method][metric] - matched[s, "ce"][metric] for s in SEEDS
            ]
            require(len(paired["by_seed"]) == len(SEEDS))
            require(
                all(
                    abs(x - y) < 2e-6
                    for x, y in zip(observed, paired["by_seed"], strict=True)
                )
            )
            require(abs(statistics.mean(observed) - paired["mean"]) < 2e-6)
            lo, hi = paired["doc95"]
            require(
                all(type(v) in (int, float) for v in (lo, hi))
                and -100 <= lo <= hi <= 100
            )
            bounds[method][metric] = [round(lo, 6), round(hi, 6)]
    return {"targets": budget, "adapter": adapter, "minus_ce": bounds}


def make():
    rows = []
    intervals = []
    ref = read(FIRST / "manifest.json")
    require(ref["seed"] == 101)
    for root, methods in [
        (FIRST, ("ce", "alm")),
        (SECOND, ("uld_ordinal", "uld_prefix")),
    ]:
        if not (root / "manifest.json").is_file():
            continue
        version = read(root / "manifest.json")
        require(version.get("reference", version) == ref)
        for method in methods:
            for n in TINY:
                file = root / f"{method}-{n}.dev.json"
                if not file.is_file():
                    continue
                data = read(file)
                require(data["id"] == version)
                rows.append(clean(data, 101, "lora", method, n))
    if (ROOT / "manifest.json").is_file():
        meta = read(ROOT / "manifest.json")
        require(
            meta["baseline"] == ref
            and meta["ranked"] == read(SECOND / "manifest.json")["ranked"]
        )
        for seed, adapter, method, end in plan():
            name = tag(seed, adapter, method)
            path = ROOT / f"{name}-{end * 128}.dev.json"
            if path.is_file():
                data = read(path)
                require(data["id"] == {"manifest": meta, "name": name})
                rows.append(clean(data, seed, adapter, method, end * 128))
        for gate in GATES:
            for adapter in TAGS:
                interval = paired_intervals(rows, meta, adapter, gate * 128)
                if interval:
                    intervals.append(interval)
    require(len(rows) >= 4)
    return {
        "schema": 1,
        "updated": max(r["at"] for r in rows),
        "rows": rows,
        "doc95": intervals,
    }


def serialized():
    return (json.dumps(make(), allow_nan=False, separators=(",", ":")) + "\n").encode()


if __name__ == "__main__":
    blob = serialized()
    Path("docs/results.json").write_bytes(blob)
    print(
        "Exported", len(json.loads(blob)["rows"]), "completed development evaluations."
    )
