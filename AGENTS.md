# Handoff for CausalBridge

The active project is the **direct** study in `direct/`. Read [CHARTER.md](CHARTER.md) and [the runbook](docs/RUNBOOK.md) first. Work from the repository root. The laptop checkout is under `~/codex/distill_diff_token`. The environment used for this run is `../CGQP/.venv/bin/python`. GitHub is a source and evidence snapshot. The live model state resides on the laptop.

## First minute of any handoff

Run these read-only checks locally before making claims about progress.

```bash
pwd
git status --short --branch
systemctl --user status direct-gemma.service --no-pager
ps -eo pid,etime,args | grep '[p]ython.*direct/run.py'
nvidia-smi
df -h .
tail -n 12 direct/train.log
cat direct/status.json
tail -n 12 direct/curve.csv
ls -lh direct/runs/*.pt
sha256sum -c evidence/protocol.sha256
```

A missing transient unit after reboot does not imply data loss. A stale status file may describe an uncommitted step. Compare file dates, processes, log checkpoints and completed development reports. Check for an active trainer even when systemd is inactive. Never run a second trainer, benchmark, check script or GPU probe on top of a live process. Do not launch training on a different machine or in cloud CI.

## Latest published milestone

The [first development cohort](evidence/FIRST_GATE.md) is complete at 101,120 tokens per arm for seed 17. At the time of the snapshot the laptop was advancing toward 500,480. This is a dated observation. Check the live files for newer progress. Seven arms showed constant argmax predictions in a post-hoc subset replay. Recheck prediction diversity at later complete cohorts while exact-step checkpoints are available. Avoid tuning against the test set. The temporary CE diagnostic hard link was released. The main rolling checkpoint was unaffected.

## State and priorities

1. The user wants to isolate the value of KD from the **first update** after causal conversion. Preserve the original model, tied frozen embeddings, full student blocks, no warm-up, seed order and data filters. This is CE plus KD, with CE-only and shuffled-target controls.
2. The original historical decoder was unavailable. The root-level pilot and the six-language study used warm-up and offset-based matching. Do not load their saved weights or present their scores as current evidence. The first direct attempt was invalidated by prefix leakage. Its local scratch metadata lives under ignored `direct/rejected/` and must never enter a run.
3. The accepted direct runner uses decoded byte prefixes. Confirm [alignment checks](docs/ALIGNMENT.md) and hashes after any environment change. Its order is seed, milestone, arm. The original seed order is 17, 29, 43. Validate all arms and seeds before making comparative conclusions. The earliest development gate is a smoke check.
4. On interruption, preserve the latest atomic checkpoint with optimizer states, up/down/mid projections and counters. Read [recovery](docs/RUNBOOK.md#recovery) before restarting. An unfinished arm resumes from the last saved update. Never reset the job merely to obtain a clean log.
5. The corpus comes exclusively from the parent project's train file. Never inspect or repurpose that project's protected test or development records. Never use CausalBridge test outcomes for tuning or early selection. The direct test gates are 10M and 50M only.
6. The laptop has tight storage. Check free space and AC power. Do not delete other workspaces, caches, prior checkpoints, models or user files. Never bypass the CUDA or disk guards. Record blockers and completed milestones precisely.
7. Keep automated publishing off. Review the exact staged file list before any authorized push. No data, sample text, model weights, optimizer states, private credentials, host logs or per-document predictions in Git. The published snapshots are aggregate only.

## Reporting

Quote actual training tokens, KD position counts, seed, number of complete arms and split. Distinguish a CUDA allocation, a smoke run, a successful checkpoint replay, a completed milestone, and a final experiment. Report macro and per-language differences, uncertainty and runtime. Do not compare native token perplexities across different vocabularies. Do not claim to have trained an encoder path or deployed a phone model.

For a new protocol revision, isolate its output directory and preserve the current trial. The trainer guards its own file hashes. Editing a running Python file will not update its loaded code and can prevent later restoration. Do not overwrite the evidence checksums to evade a mismatch.
