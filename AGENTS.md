# CausalBridge handoff

**20 December 2026 handoff.** Read the [19 December results and implementation audit](docs/RECHECK.md) and [local run guide](faithful/README.md) first. Both training windows have closed. Do not restart them. The last cutoff was 18:00 IST on 19 December 2026. Preserve the fingerprinted files in `faithful/`, the rolling checkpoints and matching evaluation markers.

The latest series in `local-runs/papers-03` has 56 completed development evaluations. Services used `causalbridge-papers-*`. The largest complete four-way comparison reached 1,000,960 targets. Learned P-KL and CE reached 2,501,120 for all three seeds. H-KL reached that budget for seeds 101 and 211 only. Seed 307 saved at 2,261,760 targets. The fixed projection has no 2,501,120 evaluation. All three paired supervised and on-policy runs finished. Inspect the local summary, status and actual checkpoint before any separately authorized continuation. The commands below include the earlier campaign.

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
cat local-runs/papers-03/summary.md
```

The timers were specific to their original windows. A transient unit can disappear on completion. Check the logs and evaluation files before identifying a failure. The 19 December snapshot can be verified without inference using `flock -n direct/run.lock ../CGQP/.venv/bin/python -B -m reports.recheck --check` on this laptop.

| Local directory | Service | Evidence |
|---|---|---|
| `local-runs/papers-03` | `causalbridge-papers-*` | 19 December recheck. See `summary.md`, milestone files and the implementation audit |
| `local-runs/shared-01` | `causalbridge-alm` | Seed 101 ALM and CE, complete through 500,480 |
| `local-runs/uld-01` | `causalbridge-uld` | Seed 101 ordinal and common-prefix ULD, complete through 500,480 |
| `local-runs/day-01` | `causalbridge-day` | Paired runs and local replay analysis. Check `status.json`, `*.dev.json`, `paired-*.json`, `stopped.json` and the log |

## Safeguards and continuation

- All training, scoring, bootstrap and numerical checks use only the local NVIDIA GPU. No hosted training or CPU model fallback. Use the existing `../CGQP/.venv/bin/python`. One trainer under `direct/run.lock`. The day service waits for ULD, power and the lock. Recheck the actual GPU and storage before a fresh launch. The [run guide](docs/EXPERIMENTS.md) covers checks and resumption.
- Never change the pinned Python files under `bridge/`, `ranked/` or `campaign/` for an existing run. The source, input, device and order fingerprints guard resumes. Keep exact milestone links, rolling checkpoints, Adam state, CUDA RNG, counters and sampler order. A progress entry can be ahead of the last save. Use a new version and new paths for new code.
- Confirm the previous unit is inactive before any authorized resume. Use the original launcher and an explicit unexpired cutoff. Do not delete completion records or overwrite earlier checkpoints. Log any failed arm, replay or parity check. Incomplete groups cannot support a paired mean.
- The encoder is separate. Preserve its frozen matrix and tied decoder-only update. No retrieval benchmark or reindexing. No parent evaluation data, prior test analysis, blind results or generation-quality claims from these dev curves.
- Keep weights, private text, credentials, per-document outputs, logs and checkpoints outside Git. Review staged changes for every authorized publication. The static site uses `docs/results.json` and `docs/recheck.json` generated from completed development aggregates. Training never pushes to GitHub.
- For follow-up work read [decision criteria](docs/IMPACT.md), [the prefix audit](docs/BASELINES.md) and [method checks](docs/METHODS.md). Report the largest **complete** paired budget, actual training time, seed and language variation, missing arms, and the LoRA-by-KD interaction. Validate later on an independently specified generation task.
