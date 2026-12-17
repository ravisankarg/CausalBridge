# The first 101,120 tokens

**Development only. Seed 17. Approximately 1% of the primary budget.** All ten recipes trained for 790 updates from the original MiniLM weights. The full development evaluation scored 60,960 next-token positions on 480 documents. The last column uses a separate diagnostic subset.

| Method | Top-1 % | NLL | Update seconds | Distinct top-1 IDs in replay |
|---|---:|---:|---:|---:|
| CE | 4.021 | 10.250 | 32.5 | 114 |
| Exact overlap | 2.057 | 10.917 | 57.4 | 1 |
| Sparse projection | 2.057 | 10.918 | 93.0 | 1 |
| Candidate scoring | 0.495 | 10.993 | 66.6 | 1 |
| Intermediate matching | 2.057 | 10.919 | 52.7 | 1 |
| Shared teacher head | 4.377 | 10.185 | 58.6 | 118 |
| Reverse projection | 2.057 | 10.907 | 64.0 | 1 |
| Dual-space KD | 4.618 | 10.162 | 74.1 | 125 |
| Full hybrid | 2.057 | 10.919 | 74.9 | 1 |
| Shuffled teacher | 2.057 | 10.907 | 59.5 | 1 |

## Why six accuracy values coincide

Overlap and projection had identical hit counts for each of 480 documents despite different losses. This observation prompted a post-hoc replay with the saved weights. For each arm, the first four development documents per language contributed 5,080 positions. We checked the replayed hit totals against each original development record in the subset.

Six methods always selected XLM-R ID 5, a period. The candidate method always selected ID 7, the piece `s`. The other three methods selected over 100 different IDs. This demonstrates concentrated argmax predictions on the replay subset. It does not imply identical probability distributions, collapse at every possible input or failure at the primary gate. The cause is unresolved. Preserve later checkpoints long enough to check whether the concentration clears.

Dual-space KD led CE by 0.597 percentage points but took about 2.28 times as long in the timed training loop. The shared teacher head also exceeded CE on this seed. The [paired intervals](first-gate.csv) resample development documents and cannot measure variation across seeds. This observation alone cannot establish practical superiority or sample efficiency.

## Records and scope

- [Paired development results](first-gate.csv), [per-language records](by_language.csv), [prediction diversity](diversity.csv) and [training roster audit](roster.csv).
- One complete ten-arm cohort was analyzed. The controlled restart was tested on the overlap arm at 49,152 tokens, then on CE at 131,072 tokens on the way to the next milestone. Rolling checkpoint files advanced until the [subsequent stop](STOP.md).
- Eleven local checks passed together with CUDA and local input tests enabled. The five portable checks run in a clean checkout without provisioned data. No primary or extension test outcomes were analyzed.
- The [study charter](../docs/DIRECT_V1.md) and [runbook](../docs/RUNBOOK.md) define the prospective comparisons. No hyperparameters, budgets, or training order were changed in response to this diagnostic.
