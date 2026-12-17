# Historical runbook for direct v1

**Retired on 17 December 2026.** These are the original instructions for an isolated historical checkout only. The outputs were moved into a [local archive](../evidence/STOP.md). Keep the legacy runner off. Use the [new plan](../CHARTER.md) for current work.

Start from the repo root on the authorized NVIDIA laptop. For an existing run, use [the handoff](../AGENTS.md) first. These steps do not authorize reinitializing a live experiment.

## Environment

Python 3.10.22, Linux, PyTorch 2.8.0+cu128, Transformers 4.56.2, NVIDIA RTX 3050 Laptop GPU with 4 GiB VRAM were used. The reference environment exists outside this repo.

```bash
PY=../CGQP/.venv/bin/python
"$PY" direct/preflight.py
python3 -m unittest discover -s tests -v
```

For a new isolated environment on the authorized host with a compatible GPU, provision the [pinned assets](DATA.md) separately. The PyTorch CUDA wheel requires extra disk space. Avoid installing another copy on a nearly full volume.

```bash
python3.10 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -r requirements.txt
"$PY" direct/preflight.py --cuda --hash-corpus
```

The CUDA flag performs a real allocation. The optional full corpus SHA-256 pass reads 38.75 GB. The index builder always verifies it too.

## New run only

Use an isolated checkout and empty generated paths. Check the index and corpus jobs are idle before preparing data.

```bash
"$PY" -u direct/index.py
"$PY" -u direct/corpus.py
"$PY" -u direct/tasks.py
sha256sum -c evidence/inputs.sha256
"$PY" direct/audit.py
CHECK_LOCAL_INPUTS=1 "$PY" -m unittest discover -s tests -v
"$PY" -u direct/benchmark.py
```

The benchmark runs all ten methods on 15 examples apiece, discarding updates. It checks causal masking and identical initialization. It never initializes the primary student from those updates. The five source-level tests also run without a model cache. Local integration checks cover splits, prefix equality, shuffle plans, whitespace, byte fallback and evaluation gates. These tests do not establish performance.

Start **one** training process. The systemd launcher uses the existing laptop venv by default. To use a different authorized local venv set an absolute path in CAUSALBRIDGE_PYTHON.

```bash
bash direct/start.sh
systemctl --user status direct-gemma.service --no-pager
tail -n 20 direct/train.log
```

For a foreground session without the transient unit, use the following command instead. Keep a long-lived terminal. Do not run both.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" -u direct/run.py
```

The driver owns the exclusive advisory lock in direct/run.lock. It waits for AC where a Mains adapter is reported. The unit is transient and does not configure login startup, sleep inhibition, reboot or a cloud service. Sleep pauses work. A reboot or logout can stop the unit.

## Artifacts

| Path relative to direct/ | Meaning |
|---|---|
| train.log | Local timestamps, checkpoint confirmations, completed dev metrics and failures for the systemd launcher |
| status.json | Progress every 128 updates or end of stage. A newer status than the last checkpoint may have to be replayed. |
| runs/SEED-ARM.pt | Rolling resume, including the partial trainable student state, bridge states, AdamW moments, step, source hashes, counters and training seconds |
| curve.csv | Development summaries. Rows appear after evaluation. Native teacher numbers have a different vocabulary. |
| runs/SEED-ARM-TOKENS.dev.json | Completed gate marker, language-level metrics and per-document sufficient statistics |
| runs/SEED-ARM-TOKENS.test.json | Held-out metrics and supervised probes at primary and extension gates only |
| runs/17-ARM.final | Seed 17 trainable parameters retained after 50M. Reattach the original frozen table to use them. |

Atomic writes replace the previous checkpoint after fsync. The training loop saves at step 384 in the first tranche, every 1,024 steps, on a detected AC interruption and at each milestone. No new epoch is started between tranches. The 10M decision point preserves scores, not an immutable copy of the model. The last stage releases each finished rolling resume. Seed 29 and 43 retain scores only when finished. Budget for ten rolling resumes, one temporary save, metadata and final seed-17 states. The driver stops before writing checkpoints if free disk falls below 1.32 GB.

Each LM record stores number of native tokens, UTF-8 bytes, matched student positions, four sums over all positions and four sums excluding the first. Each quartet is NLL sum, top-1, top-5 and top-10 hits. The measured training clock excludes checkpoints, evaluation and model loading. The peak allocation is a PyTorch allocator statistic, not whole-device utilization.

## Recovery

1. Inspect the unit, process, GPU, file timestamps, free space and log. If the run is active, let it continue. To intentionally pause, wait for a logged checkpoint and use `systemctl --user stop direct-gemma.service`. A hard interruption can lose the updates since the previous completed write.
2. Verify the exact source and input fingerprints with `sha256sum -c evidence/protocol.sha256` and `sha256sum -c evidence/inputs.sha256`. Do not promote a temporary file over a known-good checkpoint. Stop on any protocol or source mismatch.
3. When idle, check the actual trainer environment with `"$PY" direct/preflight.py --cuda`. If storage is low, preserve state and arrange safe capacity before resuming. There is no CPU fallback.
4. Use `bash direct/start.sh` once. Verify the log shows a start at the last saved token count and subsequent advancement. Restoring at the end of training for a gate may cause evaluation to rerun. A completed dev marker skips the gate.
5. The optional `"$PY" direct/check.py` replay test is deliberately specific to seed 17 CE at exactly 790 updates, before its rolling checkpoint advances. Run it only when idle and after that dev report exists. It checks 201 optimizer states, four development records, one in-memory training update and a cold development probe. It never rewrites the training checkpoint.

## Interpretation

The [charter](DIRECT_V1.md) defines which endpoints support claims. Compare complete paired cohorts only. Keep the paper-facing snapshot separate from the live directory and state which gates are missing. Do not open test outcomes for tuning. The historical pilot scripts at repository root have their own entrypoints and artifacts.

## Analysis after a gate

`python3 direct/status.py` reads saved development aggregates while training continues. It does not use the GPU or open test outcomes. The following numerical analyses require an **idle** GPU and a complete cohort. They fail closed before opening outcomes if any requested cell is missing.

```bash
"$PY" direct/analyze.py --split dev --stage 0 --seed 17
"$PY" direct/analyze.py --split test --stage 5
"$PY" direct/analyze.py --split test --stage 7
```

Stages are zero-based in charter order. Test analysis requires all ten methods and three seeds, even if a single method has finished. The script writes local paired and per-locale CSVs. It verifies code, data tranche, probe and split hashes. For top-1 accuracy it uses 50,000 paired bootstrap draws over documents within language, preserving method and seed pairing. It reports percentile intervals with a Bonferroni correction for nine comparisons against CE. Intervals describe sample uncertainty conditional on the seeds. Inspect the three individual deltas before claiming robustness. Single-seed development comparisons are exploratory.

The numerical analysis also has a constant-effect GPU test. Run this only when the training process is stopped. It takes the same exclusive lock as the trainer.

```bash
CHECK_CUDA_ANALYSIS=1 "$PY" -m unittest discover -s tests -p test_scoring.py -v
```

When run with a single development seed, the analyzer also checks **prediction diversity**. It replays the first four development documents per locale for each still-available checkpoint at exactly that gate and verifies every top-1 hit count against the original records. It reports distinct argmax IDs and modal token count over 5,080 positions, a subset of the 60,960 development positions. Scores at the wrong step are skipped. A local hard link named `direct/runs/SEED-ARM-TOKENS.ref` may temporarily preserve a matching checkpoint across atomic replacement. Release only the diagnostic link after the replay. Check disk space before retaining any links.

## Resource planning

The initial ten-method microbenchmark projected approximately 10.5 days of uninterrupted training updates for three seeds through 50M at the measured rates. This is an estimate from brief runs. It excludes the much larger test evaluations, checkpoints, interruptions, thermal effects and other activity. The primary 10M gate is reached within each seed before its 25M and 50M extensions. It is not a 10M sweep of all seeds before any extension.

The ten simultaneous rolling checkpoints occupy about 2.67 GB in total. Temporary writes can require another 272 MB. Seed-17 final parameters will occupy about 877 MB after that seed completes. Additional disk usage elsewhere on the same partition may trigger the space guard before the full study finishes.
