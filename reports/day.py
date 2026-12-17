"""Read-only status and paired development summary. No model loading or test access."""

import json
import statistics

from campaign.plan import FIRST, GATES, METHODS, ROOT, SECOND, SEEDS, TAGS
from reports.aggregate import make, read


def line(label, result):
    x = result["top1_pp"]
    by_seed = ", ".join(f"{v:+.3f}" for v in x["by_seed"])
    lo, hi = x["doc95"]
    print(
        f"| {label} | {x['mean']:+.3f} | {by_seed} | [{lo:+.3f}, {hi:+.3f}] | "
        f"{result['nll']['mean']:+.4f} | {result['context_top1_pp']['mean']:+.3f} | "
        f"{result['context_nll']['mean']:+.4f} |"
    )


def status(root):
    if not (root / "status.json").is_file():
        return
    x = read(root / "status.json")
    saved = {}
    with (root / "train.log").open() as f:
        for raw in f:
            if not raw.startswith("{") or not raw.endswith("}\n"):
                continue
            record = json.loads(raw)
            if record.get("saved"):
                name = (
                    record.get("seed", 101),
                    record.get("adapter", "lora"),
                    record["method"],
                )
                saved[name] = record["targets"]
    key = (x["seed"], x.get("adapter", "lora"), x["method"])
    durable = saved.get(key)
    print(
        f"- {root.name} last observation {x['at']} · {key[0]} / {key[1]} / {key[2]} · "
        f"{x['targets']:,} tokens · last logged save {durable if durable else 'unknown'}"
    )
    for name in ("complete", "stopped"):
        file = root / f"{name}.json"
        if file.is_file():
            print(f"  {name} at {read(file)['at']}")


def group(rows, targets, adapter):
    return {
        (r["seed"], r["method"]): r
        for r in rows
        if r["targets"] == targets
        and r["adapter"] == adapter
        and r["method"] in METHODS
    }


def main():
    print("# CausalBridge development summary\n")
    print("Last log records only. Check systemd for current activity.\n")
    for root in (FIRST, SECOND, ROOT):
        status(root)
    data = make()
    rows = data["rows"]
    print(f"\n## Scores through {data['updated']}\n")
    print(
        "| Tokens | Embeddings | Seed | Method | Top-1 % | Top-5 % | NLL | BPB | Seconds | CE labels |"
    )
    print("|---:|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in sorted(
        rows, key=lambda a: (a["targets"], a["adapter"], a["seed"], a["method"])
    ):
        m = r["macro"]
        print(
            f"| {r['targets']:,} | {r['adapter']} | {r['seed']} | {r['method']} | "
            f"{m['top1']:.3f} | {m['top5']:.3f} | {m['nll']:.4f} | {m['bpb']:.4f} | "
            f"{r['seconds']:.1f} | {r['ce']:,} |"
        )
    full = []
    required = {(s, m) for s in SEEDS for m in METHODS}
    for g in GATES:
        n = g * 128
        paired = 0
        for adapter in TAGS:
            selected = group(rows, n, adapter)
            if not selected:
                continue
            print(f"\n## {n:,} targets with {adapter} · {len(selected)}/9\n")
            if selected.keys() != required:
                print("Incomplete. Excluded from three-seed comparisons.")
                continue
            paired += 1
            for method in METHODS:
                scores = [selected[s, method] for s in SEEDS]
                avg = statistics.mean(r["macro"]["top1"] for r in scores)
                cost = statistics.mean(r["seconds"] for r in scores)
                print(
                    f"- {method} mean top-1 {avg:.3f}% · mean update time {cost:.1f} s"
                )
            path = ROOT / f"paired-{adapter}-{n}.json"
            if not path.is_file():
                print("\nNo verified document replay yet.")
                continue
            record = read(path)
            assert record["manifest"] == read(ROOT / "manifest.json")
            assert record["targets"] == n and record["adapter"] == adapter
            assert record["seeds"] == list(SEEDS)
            print(
                "\n| Contrast | Top-1 pp | Seeds 101, 211, 307 | Document 95% | NLL | Context pp | Context NLL |"
            )
            print("|---|---:|---|---|---:|---:|---:|")
            for key, label in [("scores", ""), ("lora_minus_fixed", "LoRA − fixed · ")]:
                for m, values in record.get(key, {}).items():
                    line(label + m, values)
        if paired == 2:
            full.append(n)
    print("\nLargest 18-run paired budget", f"{max(full):,}" if full else "pending")
    print(
        "\nOrdinal ULD is diagnostic only. Document intervals condition on three seeds. "
        "Context measures the benefit of correct vs rotated passages. Development scores only."
    )


if __name__ == "__main__":
    main()
