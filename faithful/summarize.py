"""Aggregate development deltas on CUDA for completed pairs only."""

import json

import torch

from bridge.engine import exclusive
from bridge.run import atomic, now, report
from campaign.plan import FIRST, LANGS, ROOT, SECOND, SEEDS

from .common import OUT, setup

METRICS = ("top1", "top5", "nll", "bpb")


def contrasts(seed):
    for n in [101120, 500480, 1000960, 2501120]:
        ce = (
            FIRST / f"ce-{n}.dev.json"
            if seed == 101 and n <= 500480
            else ROOT / f"{seed}-lora-ce-{n}.dev.json"
        )

        def arm(m, n=n):
            return OUT / f"{seed}-{m}-{n}.dev.json"

        for m in ["pkl", "pkl_fixed", "hkl"]:
            yield f"{m} vs CE", n, arm(m), ce, "attached"
        yield "pkl vs pkl_fixed", n, arm("pkl"), arm("pkl_fixed"), "map"
        if n <= 500480 and seed == 101:
            yield (
                "alm-release vs alm",
                n,
                arm("alm-release"),
                FIRST / f"alm-{n}.dev.json",
                "diagnostic",
            )
            yield (
                "uld-release vs uld_ordinal",
                n,
                arm("uld-release"),
                SECOND / f"uld_ordinal-{n}.dev.json",
                "diagnostic",
            )
            yield (
                "nemo-release vs pkl_fixed",
                n,
                arm("nemo-release"),
                arm("pkl_fixed"),
                "diagnostic",
            )
            for m in ["alm", "uld", "nemo"]:
                yield f"{m}-release vs CE", n, arm(m + "-release"), ce, "single"

    def warm(m):
        return OUT / f"{seed}-opd640-{m}-20.dev.json"

    yield (
        "SFT vs CE",
        20,
        warm("sft"),
        ROOT / f"{seed}-lora-ce-2501120.dev.json",
        "attached",
    )
    for m in ("simple", "simct"):
        yield f"{m} vs SFT", 20, warm(m), warm("sft"), "attached"
    yield "simct vs simple", 20, warm("simct"), warm("simple"), "policy"


def tensor(result):
    assert result["macro"]["positions"] == 60960
    return torch.tensor(
        [[result["langs"][lang][k] for k in METRICS] for lang in LANGS],
        device="cuda",
        dtype=torch.float64,
    )


def aggregate():
    groups = {}
    vectors = {}
    stamp = now()
    lines = [
        "# CausalBridge local recheck",
        "",
        stamp + "  ·  Development only. Deltas are arm minus control.",
        "A budget of 20 means two epochs of 640 responses. Other budgets count student targets.",
        "Release variants are one-seed diagnostics. Update times exclude startup and evaluation.",
        "",
        "| Pair | Budget | Seed | Top-1 % | Δ pp | Δ top-5 pp | Δ NLL | Δ BPB | Update s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for contrast, gate, arm, base, kind in contrasts(seed):
            key = f"{contrast} @ {gate}"
            single = kind in ("diagnostic", "single")
            g = groups.setdefault(
                key, {"pairs": {}, "missing": [], "diagnostic": single}
            )
            if not arm.exists() or not base.exists():
                g["missing"].append(seed)
                continue
            a, b = (json.loads(path.read_bytes()) for path in (arm, base))
            assert a["id"]["seed"] == seed
            if kind in ("attached", "single"):
                assert a["control"] == b["macro"]
            if kind in ("map", "policy"):
                assert (
                    a["id"]["order"] == b["id"]["order"]
                    and a["id"]["files"] == b["id"]["files"]
                )
                assert a["control"] == b["control"]
            if kind == "policy":
                assert (
                    a["id"]["anchor"] == b["id"]["anchor"]
                    and a["id"]["targets_sha"] == b["id"]["targets_sha"]
                )
            diff = tensor(a) - tensor(b)
            delta = diff.mean(0).tolist()
            vectors.setdefault(key, []).append(diff)
            g["pairs"][seed] = {
                "arm": arm.name,
                "control": base.name,
                "delta": delta,
                "update_s": a["update_s"],
                "control_update_s": b["update_s"],
                "per_language": dict(zip(LANGS, diff.tolist())),
            }
            fields = " | ".join(f"{value:+.5f}" for value in delta)
            lines.append(
                f"| {contrast} | {gate} | {seed} | {a['macro']['top1']:.4f} | {fields} | {a['update_s']:.1f} |"
            )
    lines.extend(
        [
            "",
            "## Complete three-seed groups",
            "",
            "| Contrast | Mean Δ pp | Seed SD pp | Mean Δ NLL |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, g in groups.items():
        if g["diagnostic"] or g["missing"]:
            continue
        assert len(vectors[key]) == len(SEEDS)
        delta = torch.stack(vectors[key])
        g["mean"] = delta.mean((0, 1)).tolist()
        g["seed_sd"] = delta.mean(1).std(0).tolist()
        g["language_mean"] = dict(zip(LANGS, delta.mean(0).tolist()))
        lines.append(
            f"| {key} | {g['mean'][0]:+.5f} | {g['seed_sd'][0]:.5f} | {g['mean'][2]:+.5f} |"
        )
    lines.extend(["", "## Pending pairs", ""])
    lines.extend(
        f"- {key}, pending seeds {', '.join(map(str, g['missing']))}"
        for key, g in groups.items()
        if g["missing"]
    )
    report(
        OUT / "summary.json",
        {
            "at": stamp,
            "order": METRICS,
            "direction": "arm minus control",
            "groups": groups,
        },
    )
    atomic(OUT / "summary.md", lambda f: f.write(("\n".join(lines) + "\n").encode()))


if __name__ == "__main__":
    with exclusive():
        setup()
        aggregate()
