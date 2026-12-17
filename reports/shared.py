"""Read-only aggregate progress report for shared-01. No model, CUDA or test access."""

import json
from pathlib import Path

ROOT = Path("local-runs/shared-01")
GATES = (0, 101120, 500480)


def read(path):
    return json.loads(path.read_bytes())


def main():
    manifest = read(ROOT / "manifest.json")
    status = read(ROOT / "status.json")
    committed = {}
    for raw in (ROOT / "train.log").read_text().splitlines():
        if raw.startswith("{") and raw.endswith("}"):
            row = json.loads(raw)
            if row.get("saved"):
                committed[row["method"]] = row["targets"]
    print("Last observation", status["at"], status["method"], "seed", manifest["seed"])
    print(
        f"{status['targets']:,} student targets, {status['updates']:,} updates, {status['targets_per_sec']:,.0f} targets/s in update loop"
    )
    print("Last logged checkpoint targets by method", committed)
    print("Development scores on 60,960 positions in 10 languages")
    print("Method    Targets   Top1 %   Top5 %    NLL     BPB   Modal %  Distinct")
    for gate in GATES:
        pair = {}
        for method in ("alm", "ce"):
            name = ROOT / f"{method}-{gate}.dev.json"
            if not name.exists():
                continue
            record = read(name)
            if (
                record["id"] != manifest
                or record["method"] != method
                or record["targets"] != gate
                or len(record["langs"]) != 10
                or record["macro"]["positions"] != 60960
            ):
                raise ValueError(f"incompatible report {name}")
            m = record["macro"]
            print(
                f"{method:5} {gate:>11,} {m['top1']:8.3f} {m['top5']:8.3f} {m['nll']:6.3f} {m['bpb']:7.3f} {m['modal_pct']:9.2f} {m['distinct']:8,}"
            )
            pair[method] = m
        if len(pair) == 2 and gate:
            a, c = pair["alm"], pair["ce"]
            print(
                f"  ALM minus CE at {gate:,} targets   {a['top1'] - c['top1']:+.3f} pp top-1   {a['nll'] - c['nll']:+.4f} NLL"
            )
    print(
        "Complete"
        if (ROOT / "complete.json").exists()
        else "Incomplete. Check the service to confirm current activity."
    )


if __name__ == "__main__":
    main()
