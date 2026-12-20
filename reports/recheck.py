"""Export the closed 19 December series from completed development markers only.

Run from the project root under the trainer lock. This never loads a model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path("local-runs")
RUN = ROOT / "papers-03"
OUT = Path("docs/recheck.json")
SEEDS = (101, 211, 307)
LANGS = "en es hi ta ar ja ko kn te zh".split()
METRICS = ("top1", "top5", "nll", "bpb")
BUDGETS = (101120, 500480, 1000960, 2501120)
WARM = ("sft", "simple", "simct")


def read(path):
    return json.loads(path.read_bytes())


def check(condition, cause):
    if not condition:
        raise ValueError(str(cause))


def tensor(xs):
    return torch.tensor(xs, dtype=torch.float64, device="cuda:0")


def values(row):
    return tensor([[row[key] for key in METRICS] for row in
                   [row["macro"], *(row["langs"][lang] for lang in LANGS)]])


def scores(matrix, seconds):
    def record(row):
        return dict(zip(METRICS, [round(v, 8) for v in row.tolist()]))

    return {"seconds": round(seconds, 6), "macro": record(matrix[0]),
            "langs": {lang: record(row) for lang, row in zip(LANGS, matrix[1:])}}


def expected():
    # Freeze the publication inventory. No partial three-seed groups or future runs.
    for seed in SEEDS:
        for n in BUDGETS:
            if n != 101120 or seed == 101:
                path = (ROOT / "shared-01" / f"ce-{n}.dev.json" if seed == 101 and n <= 500480
                        else ROOT / "day-01" / f"{seed}-lora-ce-{n}.dev.json")
                yield ("ce", n, seed), path
            for method in ("pkl", "pkl_fixed", "hkl"):
                if n == 2501120 and (method == "pkl_fixed" or (method == "hkl" and seed == 307)):
                    continue
                yield (method, n, seed), RUN / f"{seed}-{method}-{n}.dev.json"
            if seed == 101 and n <= 500480:
                for method in ("alm-release", "uld-release", "nemo-release"):
                    yield (method, n, seed), RUN / f"{seed}-{method}-{n}.dev.json"
        for method in WARM:
            for step in (10, 20):
                yield (method, step, seed), RUN / f"{seed}-opd640-{method}-{step}.dev.json"


def export():
    check(torch.cuda.is_available() and "RTX 3050" in torch.cuda.get_device_name(0),
          "This export requires the local RTX 3050")
    paths = dict(expected())
    markers = {p for p in paths.values() if p.parent == RUN}
    check(len(markers) == 56 and markers == set(RUN.glob("*.dev.json")), "Unexpected inventory")
    previous = {(r["targets"], r["seed"]): r for r in read(Path("docs/results.json"))["rows"]
                if r["method"] == "ce" and r["adapter"] == "lora"}
    digests, records, groups, rows = {}, {}, {}, []
    for key, path in paths.items():
        method, n, seed = key
        data = read(path)
        ident = data["id"]
        check(data["macro"]["positions"] == 60960 and set(data["langs"]) == set(LANGS), path)
        check(ident.get("seed", data.get("seed")) == seed, path)
        matrix = values(data)
        torch.testing.assert_close(matrix[0], matrix[1:].mean(0))
        check(torch.isfinite(matrix).all().item() and data["update_s"] > 0, path)
        if method == "ce":
            check(data["targets"] == n and data["method"] == "ce", path)
            torch.testing.assert_close(matrix, values(previous[n, seed]), rtol=0, atol=0.000001)
        else:
            check(path.with_name(path.name.removesuffix(".dev.json") + ".pt").is_file(), path)
            check(ident["method"] == method.replace("-", "_"), path)
            for name, digest in ident["files"].items():
                if name.startswith(("direct/", "bridge/", "campaign/", "ranked/", "faithful/")):
                    if name not in digests:
                        digests[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
                    check(digests[name] == digest, name)
            if method in WARM:
                check(data["cursor"] == n and ident["size"] == 640, path)
                base = ("ce", 2501120, seed) if method == "sft" else ("sft", 20, seed)
            else:
                check(data["cursor"] * 128 == n, path)
                base = ("ce", n, seed)
            control = records[base]["macro"] if base in records else None
            check(data["control"] == control, path)
            if method in ("simct", "pkl_fixed"):
                ref = records["simple" if method == "simct" else "pkl", n, seed]["id"]
                for field in ("order", "files", "targets_sha", "anchor"):
                    check(ident.get(field) == ref.get(field), (path, field))

        records[key] = data
        groups.setdefault((method, n), []).append((seed, matrix, data["update_s"]))
        info = {"method": method, "updates" if method in WARM else "targets": n}
        row = dict(info, seed=seed, **scores(matrix, data["update_s"]))
        if method == "sft":
            row["generation_seconds"] = round(data["generation_s"], 6)
        if method in ("simct", "simple"):
            for field in ("draws", "kept"):
                row[field] = int(data["fields"][field])
        rows.append(row)

    means = []
    for (method, n), runs in groups.items():
        if tuple(s for s, _, _ in runs) != SEEDS:
            continue
        if n == 101120:  # Only one CE anchor exists at this budget.
            continue
        matrix = torch.stack([m for _, m, _ in runs]).mean(0)
        seconds = tensor([t for _, _, t in runs]).mean().item()
        info = {"method": method, "updates" if method in WARM else "targets": n}
        means.append(dict(info, **scores(matrix, seconds)))
    return {"schema": 1, "date": "2026-12-19", "split": "development", "adapter": "lora-rank-8",
            "seeds": SEEDS, "positions_per_evaluation": 60960, "new_evaluations": len(markers),
            "rows": rows, "means": means}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate the existing snapshot")
    args = parser.parse_args()
    output = json.dumps(export(), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    if args.check:
        check(OUT.read_text() == output, "Published snapshot differs from completed scores")
    else:
        OUT.write_text(output)
    print(f"{OUT} verified against 56 completed evaluations and 10 earlier CE controls")
