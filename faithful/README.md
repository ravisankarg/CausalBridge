# Local repeatability guide

[Research question and data](../CHARTER.md) · [Implementation differences](../docs/RECHECK.md) · [Input fingerprints](../docs/DATA.md)

Use the repository root and the existing Python environment. All model operations and numerical checks need the local NVIDIA RTX 3050 and the exclusive trainer lock. The authorized window **ended on 19 December 2026 at 18:00 IST**. The launch and training guards have expired. The commands below document how the run was conducted. Keep its pinned source intact. The old launchers remain off.

## Inspect first

```bash
date -Is
systemctl --user list-units --all 'causalbridge-papers*' --no-pager
systemctl --user list-timers --all 'causalbridge-papers*' --no-pager
nvidia-smi
df -B1 .
tail -n 12 local-runs/papers-03/train.log
cat local-runs/papers-03/summary.md
```

The current series lives in `local-runs/papers-03`. The schedule in [queue.sh](queue.sh) runs one method at a time. The source and order fingerprints, optimizer, step, RNG and cumulative update time belong to each run. Do not edit fingerprinted dependencies, delete an earlier milestone, extend the cutoff, inspect blind data, or restart while the unit or lock is active. Keep the private teacher generations, text, document keys, raw logs, metrics and checkpoint tensors outside Git.

* `checks-*.json` and `reference-old.log` record local tests. The original ALM mismatch is retained in `original-alm.json`. The reference checks execute hash-pinned upstream functions in isolation. No distributed runtime is required.
* `*.status.json` reports progress, which may lead the checkpoint. `*.pt` retains the rolling state. Exact gates have hard-linked checkpoints. A gate is complete only when the matching `*.dev.json` exists. A stopped service can also mean completion.
* `summary.md` and `summary.json` are refreshed between jobs, under the lock. They show paired differences for completed checkpoints, missing pairs, synchronized update time and per-language deltas. Seed means require all three paired runs. Standalone implementation checks use only seed 101. The first CE checkpoint exists only for seed 101 at 101,120. The 500,480 and later CE checkpoints cover all three seeds. On-policy comparisons use 20 updates over two epochs and record teacher generation separately.
* A child failure is appended to `failures.log` and its extensions are skipped. Inspect `train.log` before resuming. A controlled stop can roll back to the most recent full update. The launcher's maximum runtime, stop timer and kill timer are independent from the training loop. No training service publishes to GitHub.

## Verify the closed snapshot

The [development results](../docs/RECHECK.md#development-results) list completed and missing comparisons. With the original local files, use the following read-only check on the RTX 3050. This checks the published aggregates without running training or inference.

```bash
flock -n direct/run.lock ../CGQP/.venv/bin/python -B -m reports.recheck --check
```

## Historical verification commands

```bash
py="$PWD/../CGQP/.venv/bin/python"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
bash faithful/sources.sh
flock -n direct/run.lock "$py" -B direct/preflight.py --cuda --hash-corpus
"$py" -Bu -m bridge.checks
"$py" -Bu -m ranked.checks
"$py" -Bu -m faithful.check_x
"$py" -Bu -m faithful.check_sim
bash faithful/tokenkit.sh
"$py" -Bu -m faithful.check_release
"$py" -Bu -m faithful.check_arms
"$py" -Bu -m faithful.train_sim sft 101
"$py" -Bu -m faithful.check_sim_release
```

The JAX reference requires GPU-only plugins. The following dependencies were installed in a private ignored target directory once, leaving the trainer's environment untouched. Only the Tokenkit check puts that directory on its Python path. It sets `JAX_PLATFORMS=cuda`, disables preallocation and verifies the CUDA device.

```bash
"$py" -m pip install --no-deps --target local-runs/source-02/jaxcuda \
  jax==0.5.3 jaxlib==0.5.3 jax-cuda12-plugin==0.5.3 jax-cuda12-pjrt==0.5.3 \
  opt_einsum==3.4.0 ml_dtypes==0.5.1 scipy==1.15.3 nvidia-cuda-nvcc-cu12==12.8.93
```

## Run order

Validate the stored source checksums, local power, free space, input digests and active services first. The queue expects the original campaign's matched control checkpoints on this laptop. Initial metrics are verified before X-Token training. The SFT preparation replays its seed's CE checkpoint before selecting responses. Generation and SFT can be resumed from their saved state. Both OPD arms verify their warm checkpoint and response-archive hashes.

```bash
bash faithful/launch.sh queue3 /bin/bash faithful/queue.sh
```

Individual methods accept document counts for X-Token and the implementation controls. OPD uses the full two-epoch schedule. These examples are for debugging in an idle authorized window. Use a distinct service name for an authorized restart with the same fingerprints. A new experiment or changed source needs a fresh output path.

```bash
"$py" -Bu -m faithful.train_release alm 790
"$py" -Bu -m faithful.train_release uld 790
"$py" -Bu -m faithful.train_release nemo 790
"$py" -Bu -m faithful.train_x pkl 101 3910
"$py" -Bu -m faithful.train_x pkl_fixed 101 3910
"$py" -Bu -m faithful.train_x hkl 101 3910
"$py" -Bu -m faithful.train_sim sft 101
"$py" -Bu -m faithful.train_sim simct 101
"$py" -Bu -m faithful.train_sim simple 101
"$py" -Bu -m faithful.summarize
```

## Failures and development history

* The initial learned P-KL run in `papers-02` completed 101,120 targets, seed 101. It scored 4.5653% top-1, 11.9127% top-5 and NLL 7.6891 in 91.02 update seconds. The subsequent H-KL attempt failed before its first update because Gemma's tokenizer lists an added ID beyond the LM head. Its logs and pre-fix source are kept separately. The current series uses head width and bounds every mapped ID. It starts new X-Token arms from scratch.
* A duplicate EOS triggered the initial SimCT overlap assertion. The corrected mapping keeps a single EOS role pair. The first BF16 serial versus batched Gemma comparison also failed a strict logit tolerance. Identical-shape head outputs matched exactly. On the checked prompt the batch-shape change gave a 0.375 maximum logit difference, 0.03093 total variation and unchanged top prediction. FP32 student body and gradients were checked separately. The algorithm records sampled IDs that differ under re-encoding. Read the scope limitations in the audit.
* The first ULD parity harness attempted to reuse a freed autograd graph. The corrected check retains that graph for the second gradient comparison. Both earlier local suites passed the nonzero optimizer restart and frozen-weight checks. Use the newer reference reports to distinguish implementation differences from those restart checks.
