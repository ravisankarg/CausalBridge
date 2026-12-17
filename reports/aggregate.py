"""Allowlisted development aggregates. No training text, private paths or model state."""

import datetime as dt
import json
import math
import statistics
from pathlib import Path

from campaign.plan import FIRST, LANGS, ROOT, SECOND, plan, tag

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


def make():
    rows = []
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
    require(len(rows) >= 4)
    return {"schema": 1, "updated": max(r["at"] for r in rows), "rows": rows}


def serialized():
    return (json.dumps(make(), allow_nan=False, separators=(",", ":")) + "\n").encode()


if __name__ == "__main__":
    blob = serialized()
    Path("docs/results.json").write_bytes(blob)
    print(
        "Exported", len(json.loads(blob)["rows"]), "completed development evaluations."
    )
