# CausalBridge handoff

Read [the charter](CHARTER.md), [current protocol](docs/EXPERIMENTS.md) and [data contract](docs/DATA.md). The original converted-encoder experiment was [stopped and archived](evidence/STOP.md). Keep `direct/run.py`, `direct/start.sh` and the historical pilots off. The active pipeline imports the frozen corpus utilities only. Running the legacy trainer in this checkout would begin a new old-protocol run.

## Inspect first

Use the repository root. Status commands and reports require no model inference.

```bash
date -Is
git status --short --branch
systemctl --user list-units --all 'causalbridge*' --no-pager
systemctl --user list-timers --all --no-pager | grep causalbridge
nvidia-smi
df -h .
tail -n 5 local-runs/{shared-01,uld-01,day-01}/train.log
python3 -B -m reports.day
```

The 17 December 2026 training window ends at **18:00 IST**. The independent stop timers are specific to this window. No extension is authorized by this run. A transient unit can disappear on completion. Check completion files and logs before identifying a failure. The ULD screen completed at 08:58 IST and the day queue started seed 211. The one-time local summary timer is scheduled for 18:00:05 IST and writes `local-runs/day-01/summary.md` after the cutoff. The public site is a reviewed snapshot.

| Local directory | Service | Evidence |
|---|---|---|
| `local-runs/shared-01` | `causalbridge-alm` | Seed 101 ALM and CE, complete through 500,480 |
| `local-runs/uld-01` | `causalbridge-uld` | Seed 101 ordinal and common-prefix ULD, complete through 500,480 |
| `local-runs/day-01` | `causalbridge-day` | Paired runs and local replay analysis. Check `status.json`, `*.dev.json`, `paired-*.json`, `stopped.json` and the log |

## Safeguards and continuation

- All training, scoring, bootstrap and numerical checks use only the local NVIDIA GPU. No hosted training or CPU model fallback. Use the existing `../CGQP/.venv/bin/python`. One trainer under `direct/run.lock`. The day service waits for ULD, power and the lock. Recheck the actual GPU and storage before a fresh launch. The [run guide](docs/EXPERIMENTS.md) covers checks and resumption.
- Never change the pinned Python files under `bridge/`, `ranked/` or `campaign/` for an existing run. The source, input, device and order fingerprints guard resumes. Keep exact milestone links, rolling checkpoints, Adam state, CUDA RNG, counters and sampler order. A progress entry can be ahead of the last save. Use a new version and new paths for new code.
- Confirm the previous unit is inactive before any authorized resume. Use the original launcher and an explicit unexpired cutoff. Do not delete completion records or overwrite earlier checkpoints. Log any failed arm, replay or parity check. Incomplete groups cannot support a paired mean.
- The encoder is separate. Preserve its frozen matrix and tied decoder-only update. No retrieval benchmark or reindexing. No parent evaluation data, prior test analysis, blind results or generation-quality claims from these dev curves.
- Keep weights, private text, credentials, per-document outputs, logs and checkpoints outside Git. Review staged changes for every authorized publication. The static site uses `docs/results.json` generated from completed development aggregates. Training never pushes to GitHub.
- For follow-up work read [decision criteria](docs/IMPACT.md), [the prefix audit](docs/BASELINES.md) and [method checks](docs/METHODS.md). Report the largest **complete** paired budget, actual training time, seed and language variation, missing arms, and the LoRA-by-KD interaction. Validate later on an independently specified generation task.
