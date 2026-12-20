# ALM, CE and the prefix audit

**17 December 2026.** Local discovery run `shared-01`, seed 101, ALM followed by an independently initialized matched CE control. Each stops at 500,480 targets. This is a development screen. The earlier encoder-conversion results cannot serve as the control. The [second screen and paired runs](EXPERIMENTS.md) add ordinal ULD as a diagnostic and common-prefix ULD as an adaptation.

## How to choose a method

Prioritize a published algorithm with released implementation, evidence of uptake in cross-tokenizer research, a loss that works on raw multilingual text from the first update and a feasible exact computation on 4 GiB. Verify information available at training prefixes before admitting a method to a causal comparison. Citation counts indicate uptake and favor older papers. They are neither a ranking of performance nor an assertion of novelty.

| Paper | Evidence of uptake | Decision |
|---|---|---|
| [Approximate Likelihood Matching, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html) | [44 citing papers in the MLSanity map through 20 Oct 2026](https://mlsanity.com/paper/2503.20083/) | First. Matches how much probability each model assigns to the same text spans. Works with ordinary next-token data and different vocabulary sizes. |
| [Universal Logit Distillation, TMLR 2025](https://github.com/Diabolocom-Research/ULD-Loss/tree/6070212b9c819c8a0d63c0b089b6a4c45b96d1d2) | [71 mapped citations through 24 Nov 2026](https://mlsanity.com/paper/2402.12030/) | Strong reference for sorted distributions. The ordinal alignment in [Eq. 4](https://arxiv.org/pdf/2402.12030) often compares unequal prefixes in this corpus. Keep that experiment separate from the causal comparison. Any shared-prefix version must be labeled as a modification. |
| [X-Token v2](https://arxiv.org/html/2605.21699v2) | [3 mapped citations through 25 Oct 2026](https://mlsanity.com/paper/2605.21699/) | Candidate for a subsequent offline comparison. Requires a verified chunk merge, projection and support selection. The former projection experiment does not qualify. |
| [SimCT v5](https://arxiv.org/html/2605.07711v5) | [13 mapped citations through 19 Oct 2026](https://mlsanity.com/paper/2605.07711/) | Reserve for the separate on-policy comparison with a matched instruction warm start. See [method checks](METHODS.md). |

The four snapshots come from the same curated map at different dates and can change as the index evolves. Recheck before publication.

## What is implemented

[NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2025/file/720f9f5dc751eb56952ae4fee2398f73-Paper-Conference.pdf), sections 3 and appendix B. Reference source at Tokenkit revision `bcacdef43fb01397ff562ed397bddf9c20273194` includes the [full loss](https://github.com/bminixhofer/tokenkit/blob/bcacdef43fb01397ff562ed397bddf9c20273194/tokenkit/training/losses.py), [training loop](https://github.com/bminixhofer/tokenkit/blob/bcacdef43fb01397ff562ed397bddf9c20273194/scripts/cross_tokenizer_distill.py) and [gradient normalization](https://github.com/bminixhofer/tokenkit/blob/bcacdef43fb01397ff562ed397bddf9c20273194/tokenkit/training/multitask.py).

1. Use the full normalized string, native BOS and the finest nonempty exact decoded byte endpoints. The last endpoint includes the end of the string. Compute autoregressive log probabilities of all observed tokens. Compute the next-token probability mass beginning with space, tab, newline or a special token after each endpoint, including the last.
2. Merge through neighboring chunks until the teacher's boundary probability exceeds 0.1. Keep the final remainder. Sum log probabilities per model within each merged span and add its final log boundary probability. The [local implementation](../bridge/objectives.py) uses cumulative sums over two different token sequences.
3. Divide each adjusted log probability by 100, subtract 1e-6, then use binary cross-entropy with the teacher as the detached soft target. Average over merged chunks. This has the same student derivative as forward binary KL. The scalar reported as KD includes teacher entropy.
4. Combine next-token CE and ALM from update one with GradMag using normalized inverse gradient norms on the last causal block. Compute weights per document before accumulating five documents. The logged KD weight is a multiplier on losses of different scales. It is not a percentage of learning attributable to the teacher.

This is a PyTorch transfer of the subword algorithm to a different initialization, tokenizer pair, language mixture and budget. The local implementation uses native decoding instead of Tokenkit's tokenizer conversion, and our own batch size, optimizer schedule and BF16 execution. It was checked against an independent explicit small-tensor probability calculation and gradients. No end-to-end parity test with the upstream JAX trainer or claim of reproducing original benchmark scores.

## Fixed pilot configuration

- Frozen Gemma 3 270M base and frozen 250,002 × 384 FP16 MiniLM vocabulary. Rank-8 LoRA, scale 1, tied in the decoder input and output, initialized with zero A and random B. Fresh 12-block causal model, 12 attention heads, width 384, FFN 1,536, rotary positions, RMSNorm, GELU, no dropout. Trainable parameters 23,246,352. The retrieval encoder is not loaded or modified. Actual deployment sharing across instances remains to be measured.
- Seed 101. Use the original 79- and 391-per-language tranche indexes with deterministic, balanced document order. 128 student targets per document. One document per forward, five per update. AdamW, zero weight decay, betas 0.9 and 0.999, gradient clip 1. LR grows linearly to 3e-4 over 32 updates, then stays constant. No CE-only warm start. Same initialization and example order for the CE comparison. No teacher in CE.
- Measure the native student on 480 dev documents initially, at 158 updates (101,120 targets) and 782 updates (500,480 targets). 60,960 scored positions exclude the first target per document. Bits per byte includes all targets. Save per-language and macro NLL, top-1, top-5, copy rate, BPB, global argmax diversity and modal share. Training seconds exclude scoring, checkpoints and model loading. Never inspect the archived test results.
- Treat the first pair as an engineering check. Compare top-1 and NLL at identical target counts and inspect per-language regressions, diversity and cost. If a benefit appears, confirm it on fresh seeds and at fixed wall time with tuned CE before selecting the method. A disagreement between loss and accuracy or an unstable seed is a finding to investigate.

## Prefix audit

Independent native tokenizer decoding checked both sides against the same source prefix at every initial shared endpoint, including the final endpoint. An equal prefix closes a text span. It does not imply equal token IDs, aligned intermediate tokens, a correct prediction or a good teacher. The final training loss can merge several initial spans.

| Split | Documents | Shared endpoints checked | Unequal decoded prefixes at those endpoints |
|---|---:|---:|---:|
| Development | 480 | 52,942 | 0 |
| Training screen | 3,910 | 430,605 | 0 |

For comparison, pairing by ordinal prediction position through the shorter sequence gave the following counts. This table measures input alignment. See [ULD scores](https://ravisankarg.github.io/CausalBridge/#baselines) separately.

| Split | Equal text | Teacher farther ahead | Teacher behind | Incomplete byte sequence |
|---|---:|---:|---:|---:|
| Development | 4,775 | 19,857 | 35,348 | 16 |
| Training screen | 40,070 | 160,008 | 287,653 | 88 |

## Laptop operation

Use the repository root. Check the active unit and storage before any GPU work. These commands only inspect the first screen. For subsequent services see [the handoff](../AGENTS.md).

```bash
systemctl --user status causalbridge-alm.service --no-pager
python3 -B reports/shared.py
tail -n 6 local-runs/shared-01/train.log
cat local-runs/shared-01/status.json
ls -lh local-runs/shared-01
```

Only when idle, the following are preflight, alignment audit, CUDA checks and bounded start or resume, respectively.

```bash
py=../CGQP/.venv/bin/python
mkdir -p local-runs/shared-01
"$py" -B direct/preflight.py --cuda --hash-corpus
"$py" -B -m bridge.data
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$py" -Bu -m bridge.checks
bash bridge/start.sh
```

The runner holds the same exclusive lock as the retired trainer. The checks include nonzero and zero adapters, CE and ALM value and gradient checks, causal suffix invariance, zero-KD optimizer equivalence and a disposable optimizer restore with nonzero ALM. It compares the whole frozen table against the source. No test split is scored.

The transient service uses AC power and writes atomic checkpoints after update 1, every 50 updates and at each evaluation. Milestones have hard links to the exact weights and optimizer. A later rolling checkpoint replaces the old inode. A status record can lead the resume file. Inspect the log for the latest saved step. If interrupted, keep this exact source and environment. After confirming the unit has exited, resume with the same launcher. A completed screen leaves `complete.json`. Never delete outputs to trigger another run. Use a fresh directory and separate version for a changed protocol. No test analysis, automatic long training or external upload is triggered.
