# Reference implementations and fidelity checks

**19 December 2026 update.** The [implementation audit](RECHECK.md) documents the equation-based transfers, tests of the released kernels, and remaining differences. The following checklist records the 17 December plan.

For ALM, the first published baseline, and the ULD position audit see [the first screen](BASELINES.md). See [the experiment guide](EXPERIMENTS.md) for both ULD implementations and training commands. The [follow-up](RECHECK.md#development-results) separates X-Token from the warm-start SimCT comparison.

The old sparse projection and four-choice candidate losses remain labeled **legacy variants**. The references below were selected on 17 December 2026. The guides and example configurations were checked at these commits. The audit records which loss and gradient checks passed and where the implementations differ.

## X-Token

Use [paper v2, §3 and Algorithm 1](https://arxiv.org/html/2605.21699v2), [NeMo RL guide](https://github.com/NVIDIA-NeMo/RL/blob/200dc86e48e6688fec3456ed964e4d2bc46c4915/docs/guides/xtoken-off-policy-distillation.md) and [example configuration](https://github.com/NVIDIA-NeMo/RL/blob/200dc86e48e6688fec3456ed964e4d2bc46c4915/examples/configs/xtoken_off_policy_distillation.yaml).

- Begin with P-KL. Align decoded spans, combine autoregressive factors for each candidate within a chunk, normalize and compare with a brute-force fixture. Distinguish teacher support selection from mapping sparsity. Check the released implementation's microbatch-wide support against the paper. Verify identical support when chunking to fit memory.
- Canonicalize decoded tokens and whitespace, use the entire teacher decomposition before selecting and normalizing four destinations per student row. Test collisions, repeated IDs, unmapped mass and special tokens. Validate projection into teacher space, restriction to 8,192 teacher entries, normalization and forward KL. Report fixed and trained projections separately.
- Reconcile paper dynamic detached CE/KD scaling with the actual loss code and configuration. Example scalar defaults by themselves cannot establish equivalence. Report any conflict as separate recipes. H-KL is a distinct method.
- Ablate chunk merge, scaling and mapping separately. The old per-position projection drops unreachable teacher entries. Never silently substitute it.

## SimCT

Use [paper v5, §3.3 and Appendix C](https://arxiv.org/html/2605.07711v5), [author workflow](https://github.com/sunjie279/SimCT/tree/cf0f33a0e6c967d4b74ea32b2dba12be01b73b9e) and [example training script](https://github.com/sunjie279/SimCT/blob/cf0f33a0e6c967d4b74ea32b2dba12be01b73b9e/scripts/ctopd/qwen25_gemma2_span_mix10k_lr5e-7.sh).

- Follow student-generated rollouts. Evaluate each model on the same decoded prefix. Form the union of shared tokens and minimal aligned units. Use per-model mean autoregressive log probability for multi-token units. Verify deduplication, probability normalization and prefix-preserving tokenization.
- Implement reverse KL with gradients through the student. Test the v5 mask at, above and below a reciprocal teacher score normalizer of 2. Record masked fractions and original teacher coverage independently. Prove masked positions contribute zero gradient. Never reverse the arguments to a helper that detaches its first input without rechecking the gradient path.
- Compare with shared-vocabulary-only SimpleOPD from a matched warm start and identical sampling policy settings. Account for SFT, rollouts and retries. Keep a separately labeled direct-from-update-one adaptation if tested. The warm-start recipe answers a different question.

## Before naming a result

Pin the exact loss and alignment source paths, dependencies and data assumptions. Record any differences between each paper, released code and local implementation. For fixed small fixtures compare candidate IDs, masks, distributions, scalar losses and gradients with a separate explicit calculation and the reference path where executable. Check that memory-saving recomputation and chunking preserve the result. Record exclusions and failed checks. A different model pair and corpus support an algorithm transfer experiment. They do not reproduce the original benchmark. If the faithful computation cannot fit 4 GiB, document the limit and identify any reduced version as an approximation.
