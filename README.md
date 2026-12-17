# CausalBridge

**Can a new multilingual decoder reuse a frozen retrieval vocabulary and benefit from a teacher with a different tokenizer?**

**[Explore results on GitHub Pages](https://ravisankarg.github.io/CausalBridge/)** · [Research charter](CHARTER.md) · [Reproduction guide](docs/EXPERIMENTS.md) · [Development scores](docs/results.json) · [Agent handoff](AGENTS.md)

The current experiments compare cross-entropy (CE), Approximate Likelihood Matching (ALM) and Universal Logit Distillation (ULD) on ten languages. The control and distilled students start from matching weights and see the same text. The main ULD variant uses common decoded prefixes. The paper's ordinal alignment is a separate diagnostic because the teacher can have seen more text.

## First development comparison

**17 December 2026 · Seed 101, rank-8 LoRA, 500,480 student tokens.** The native decoder scored 60,960 next-token predictions in 480 development passages. CE had the highest top-1 accuracy in all ten languages. Common-prefix ULD improved on ordinal ULD by 0.080 percentage points here, compared with 0.635 points at 101,120 tokens. The variants also differ in CE label count. A single seed cannot establish a durable ranking or an effect of alignment alone.

| Method | CE labels | Top-1 ↑ | Top-5 ↑ | NLL ↓ | Bits/byte ↓ | Update time |
|---|---:|---:|---:|---:|---:|---:|
| CE | 500,480 | 8.775% | 18.819% | 6.699 | 1.824 | 164 s |
| ALM | 500,480 | 7.749% | 17.208% | 6.873 | 1.868 | 532 s |
| ULD, common prefix | 500,480 | 7.664% | 18.238% | 6.946 | 1.894 | 672 s |
| ULD, ordinal diagnostic | 487,819 | 7.584% | 18.040% | 6.980 | 1.904 | 718 s |

The [interactive tables](https://ravisankarg.github.io/CausalBridge/#results) show both checkpoints, training costs, prediction diversity and per-language results. The longer study repeats the comparison across three seeds, with and without the adapter. Dedicated test outcomes remain sealed.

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
