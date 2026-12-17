# Where the direct experiment stopped

On 17 December 2026 at 06:48:50 IST the local service was stopped immediately after an atomic checkpoint. The saved status and log agree on seed 17, `project`, 169,984 updates, 21,757,952 student targets. No evaluation took place at this partial step. The original process exited, the advisory lock was released and no GPU compute job remained. This intentional stop supersedes the 50M schedule in the [original charter](../docs/DIRECT_V1.md). Seeds 29 and 43 never began in the direct study.

## Observations that motivated the new study

The last **complete** paired development comparison was 10,000,640 targets per method. One seed, 480 documents, ten equally represented languages and 60,960 scored next-token positions. Native student predictions exclude each first target. Full [curves](curve.csv) and [language breakdown](by_language.csv) include the earlier stages. Update seconds exclude evaluation and setup.

| Legacy recipe | Top-1 correct | Top-1 % | NLL | Update seconds |
|---|---:|---:|---:|---:|
| CE | 14,582 | 23.921 | 5.081 | 3,106 |
| Shared Gemma head | 14,875 | 24.401 | 5.033 | 5,464 |
| Dual-space | 14,819 | 24.309 | 5.031 | 6,973 |
| Exact overlap | 1 | 0.00164 | 10.501 | 5,556 |
| Sparse projection | 1 | 0.00164 | 10.474 | 8,824 |
| Four-choice scoring | 1 | 0.00164 | 10.668 | 6,178 |
| Hidden | 1 | 0.00164 | 10.509 | 4,726 |
| Reverse | 1 | 0.00164 | 10.435 | 6,051 |
| Hybrid | 1 | 0.00164 | 10.240 | 7,028 |
| Shuffled overlap | 1 | 0.00164 | 10.454 | 5,571 |

Seven variants had their sole correct prediction in the same development document. Five (overlap, projection, hidden, reverse and shuffled) had identical per-document counts for top-1, top-5 and top-10. Aggregate counts cannot establish the predicted token at each position. The [101,120-target replay](FIRST_GATE.md) directly verified constant argmax predictions in seven variants on a 5,080-position subset only. Whether these models lost previously acquired context sensitivity is open.

Only CE and overlap completed 25,000,960 targets. Their top-1 development accuracies were 26.429% and 0.00164%. No new test analysis was conducted. The historical sparse projection and candidate recipes are approximations. They cannot establish the performance of X-Token or SimCT.

## Local custody

The private, Git-ignored directory `.archive/2026-12-17/` preserves the original relative paths, including `direct/runs/`, logs, status, legacy pilots and the isolated rejected attempt. `moved.txt` inventories the relocated entries. `revision.txt` records source revision `3166bfbad17c00a59e393e626dbac248b863c2bb`. All ten rolling checkpoint containers passed ZIP CRC checks before relocation and SHA-256 checks afterward. The checks did not run a model or restore AdamW. These are rolling resumes, so CE, overlap and projection no longer have exact 10M weights. Inputs remain at their original paths with unchanged fingerprints.

For integrity checks on the original laptop, run from the repository root.

```bash
sha256sum -c evidence/protocol.sha256
sha256sum -c evidence/inputs.sha256
(cd .archive/2026-12-17 && sha256sum -c checkpoints.sha256)
```

The archive is local and shares the original disk. For authorized historical recovery only, use an isolated checkout of that exact revision next to the same CGQP directory. Copy the frozen inputs listed in `inputs.sha256` and the relevant archived outputs back to their recorded paths in that checkout, verify fingerprints and follow the [historical runbook](../docs/RUNBOOK.md). A fresh invocation in the cleaned workspace would start a new old-protocol run. Keep all old held-out scores sealed and rejected runs isolated.
