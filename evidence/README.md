# Evidence index

**17 December 2026 • direct study stopped.** [Stop record and last complete comparison](STOP.md) · [Development curve](curve.csv) · [Language breakdown](by_language.csv). The latest complete cohort covers ten recipes at 10,000,640 targets for seed 17. No test result is claimed.

[First complete seed-17 development comparison and prediction audit](FIRST_GATE.md)

| Check | Observed result |
|---|---|
| Pinning | [Code and exclusion hashes](protocol.sha256), [input fingerprints](inputs.sha256) |
| Split audit | 401,350 distinct normalized excerpts across 10 languages. 390,630 train, 480 dev, 10,240 test. All increment indexes checked for exact disjointness. |
| Prefix audit | [59,513 decoded development pairs](alignment.csv), zero violations. Early offset-only attempts excluded. |
| CUDA smoke | RTX 3050 Laptop GPU, causal suffix test passed. All ten cold starts produced the same first CE of 12.418945 on the benchmark batch. |
| Throughput | [14 timed updates per method](benchmark.csv) following one startup update. Excludes tokenizer preparation, map creation and held-out evaluation. Longer runs may be slower. |
| Checkpoint replay | Seed 17 CE restored at step 790 with 201 trainable student AdamW states. Four development records replayed, and a disposable in-memory step advanced to 791. The actual overlap run resumed at 49,152 tokens after a controlled interruption. |
| Probe smoke | Cold development-only supervised linear probes, 48.91% intent accuracy and 22.42% typed span F1. These are not zero-shot predictions. |

Percentages in curve.csv are language macro averages. Use BPB for comparing a teacher with a different tokenizer. Seed 0 denotes the original references and includes no training.

The [older pilot](../multi/README.md) used a different data distribution, budget, start state and alignment code. Do not combine its scores with this study.
