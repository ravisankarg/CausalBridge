# CausalBridge

**Can a new multilingual decoder reuse a frozen retrieval vocabulary and benefit from a teacher with a different tokenizer?**

**[Explore results on GitHub Pages](https://ravisankarg.github.io/CausalBridge/)** · [Research charter](CHARTER.md) · [Reproduction guide](docs/EXPERIMENTS.md) · [Development scores](docs/results.json) · [Agent handoff](AGENTS.md)

The current experiments compare cross-entropy (CE), Approximate Likelihood Matching (ALM) and Universal Logit Distillation (ULD) on ten languages. The control and distilled students start from matching weights and see the same text. The main ULD variant uses common decoded prefixes. The paper's ordinal alignment is a separate diagnostic because the teacher can have seen more text.

## Three-seed development results

**17 December 2026 · 2,501,120 student tokens per run, rank-8 LoRA.** CE had the highest mean top-1 accuracy in each of the ten languages. It also led on the multilingual average for each seed. Common-prefix ULD came closest, trailing CE by 0.637 percentage points while using four times as much training time.

| Method | Top-1 ↑ | Top-5 ↑ | NLL ↓ | Bits/byte ↓ | Mean update time | Top-1 change vs. CE, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| CE | 13.168% | 25.704% | 5.9327 | 1.6162 | 13.7 min | Reference |
| ULD, common prefix | 12.531% | 25.241% | 6.1027 | 1.6646 | 54.9 min | −0.779 to −0.500 pp |
| ALM | 11.714% | 23.350% | 6.1517 | 1.6730 | 44.2 min | −1.592 to −1.309 pp |

Each evaluation covers 60,960 next-token predictions on 480 development passages. The [paired intervals](docs/EXPERIMENTS.md#paired-analysis) resample passages within language, holding seeds 101, 211 and 307 fixed. These results describe early next-token learning in this setup. Generation quality remains unmeasured and dedicated test outcomes remain sealed.

**Embedding ablation.** All 18 runs reached 500,480 and 1,000,960 tokens. At the latter checkpoint, LoRA reduced NLL by 0.224 for CE, 0.240 for ALM and 0.213 for common-prefix ULD. At 2,501,120 tokens only seed 101 CE and ALM finished with the frozen table alone. The [results page](https://ravisankarg.github.io/CausalBridge/#results) shows their individual scores and excludes that incomplete group from seed means and adapter comparisons. The original ordinal ULD diagnostic remains available for seed 101 at the first two checkpoints.

## Experiment resources

| Resource | Contents |
|---|---|
| [Architecture](bridge/model.py) and [design rationale](docs/IMPACT.md) | Fresh 12-block decoder, one read-only word matrix and tied LoRA |
| [CE and ALM](bridge/) · [ULD](ranked/) · [method audit](docs/BASELINES.md) | Training code, exact loss choices, prefix checks and GPU tests |
| [Experiment queue](campaign/) · [development evaluator](bridge/engine.py) · [paired analysis](campaign/paired.py) | Matched seeds, checkpoint recovery, multilingual scores and uncertainty |
| [Inputs](docs/DATA.md) · [dependencies](requirements.txt) · [reports](reports/) | Source fingerprints, environment and aggregate exports |
| [Further references](docs/METHODS.md) | Requirements for later X-Token and SimCT comparisons |

## Two independent inference paths

```mermaid
flowchart LR
  E[Read-only MiniLM word table] --> R[Original retrieval encoder]
  R --> V[Search vectors]
  E --> I[Decoder input lookup]
  A[Decoder-only LoRA] --> I
  I --> B[Fresh causal blocks]
  B --> O[Tied decoder output]
  E --> O
  A --> O
  O --> T[Next token]
```

The encoder stays unchanged. The generator learns its own low-rank embedding update and causal blocks. Gemma 3 270M supplies training supervision only. The study aims to measure generation quality and incremental cost. These first results measure next-token prediction only. A matched CE-only decoder separates the effect of distillation from the effect of adapting the word table.

## Working with this repository

The [original charter](docs/DIRECT_V1.md) and [direct/](direct) preserve the original experiment. Its model and data files are provisioned locally. A clean clone contains source, protocols, tests, aggregate evidence and hashes. It cannot recover a running optimizer or reconstruct the private 38.75 GB input from Git alone.

Read [AGENTS.md](AGENTS.md) before starting any process. Keep the old trainer off. To check the committed contracts in a clean clone, run the following command with Python 3.10 or later.

```bash
python3 -m unittest discover -s tests -v
```

Numerical work, including benchmarks and probe fitting, requires the local CUDA setup. No hosted runner launches training. The [historical runbook](docs/RUNBOOK.md) applies only to the archived version.

## Prior work in this workspace

| Stage | Evidence | Interpretation |
|---|---|---|
| English feasibility pilot | [Setup](PILOT.md), [development metrics](results.md) | Short prompted-text experiment with causal warm-up |
| Six-language MASSIVE pilot | [Protocol](multi/PROTOCOL.md), [per-seed records](multi/metrics.csv), [report](multi/README.md) | Small exploratory study with a warmed student |
| Direct ten-language study | [Evidence and status](evidence/README.md) | Fresh zero-warm-up comparison with stricter alignment checks |

**Historical caveat.** Offset-based prefix alignment can accidentally give the teacher future text. We found this in the first direct attempt. Its runs were discarded. Both previous pilots also used offsets and have not been revalidated under the stricter rule. Their scores are historical diagnostics only. See [the audit](docs/ALIGNMENT.md).
