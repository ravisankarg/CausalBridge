# CausalBridge

**Can a new multilingual decoder reuse a frozen retrieval vocabulary and benefit from a teacher with a different tokenizer?**

**[Explore results on GitHub Pages](https://ravisankarg.github.io/CausalBridge/)** · [Research charter](CHARTER.md) · [Reproduction guide](docs/EXPERIMENTS.md) · [19 Dec scores](docs/recheck.json) · [17 Dec scores](docs/results.json) · [Agent handoff](AGENTS.md)

## X-Token and SimCT · 19 December 2026

**CE led on average from a fresh start. The effect of learned P-KL varied by language.** At 2,501,120 student targets, the learned projection trailed CE by 0.295 percentage points and took 2.25× the update time. All three seeds gained accuracy in English, Spanish and Korean. All three lost accuracy in Tamil, Kannada and Telugu. We have yet to establish why.

[Explore the language differences](https://ravisankarg.github.io/CausalBridge/#results) · [Implementation audit and results](docs/RECHECK.md) · [Training and verification scripts](faithful/) · [Aggregate export](reports/recheck.py)

### Next-token accuracy from fresh decoder blocks

| Method | 500,480 targets | 1,000,960 targets | 2,501,120 targets |
|---|---:|---:|---:|
| Cross-entropy (CE) | 8.696% | 10.465% | 13.168% |
| X-Token P-KL, learned map | 8.348% | 10.266% | 12.873% |
| X-Token P-KL, fixed map | 8.169% | 10.126% | No evaluations |
| X-Token H-KL | 5.721% | 7.315% | 2 of 3 seeds only |

Each mean covers seeds 101, 211 and 307, with 60,960 predictions on the same 480 development passages per seed. We used tied rank-8 LoRA for every run in this series. At the last budget, each CE run took 822.6 seconds on average, versus 1,851.5 seconds for learned P-KL. At 1,000,960 targets, learning the map improved accuracy over the fixed projection by 0.140 points.

### Distillation after supervised fine-tuning

| Stage or branch | Top-1 ↑ | Top-5 ↑ | NLL ↓ | Mean stage update time |
|---|---:|---:|---:|---:|
| CE checkpoint | 13.168% | 25.704% | 5.9327 | 822.6 s |
| Supervised warm start (SFT) | 13.208% | 25.752% | 5.9303 | 33.9 s |
| SimpleOPD from SFT | 13.197% | 25.763% | 5.9290 | 275.3 s |
| SimCT from SFT | 13.198% | 25.772% | 5.9290 | 448.2 s |

**SimCT and SimpleOPD were nearly tied.** The difference in correct predictions was −3, 0 and +5 across the three seeds. SimCT used 63% more update time during on-policy training. Both branches reduced NLL slightly and fell just below the supervised warm start on top-1 accuracy. Each used 20 updates on 640 multilingual prompts per seed. Shared response generation took an additional 161–273 seconds per seed.

The [audit](docs/RECHECK.md) distinguishes our transfers of the algorithms from the authors’ released implementations. We used a different model pair, corpus and training budget. These exploratory results describe next-token prediction in this setting. Generation quality, statistical significance for the new comparisons and blind test performance remain open.

## CE, ALM and ULD · 17 December 2026

**2,501,120 student targets per run, rank-8 LoRA.** Among these three methods, CE had the highest mean top-1 accuracy in each of the ten languages. It also led on the multilingual average for each seed. Common-prefix ULD came closest, trailing CE by 0.637 percentage points while using four times as much training time.

| Method | Top-1 ↑ | Top-5 ↑ | NLL ↓ | Bits/byte ↓ | Mean update time | Top-1 change vs. CE, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| CE | 13.168% | 25.704% | 5.9327 | 1.6162 | 13.7 min | Reference |
| ULD, common prefix | 12.531% | 25.241% | 6.1027 | 1.6646 | 54.9 min | −0.779 to −0.500 pp |
| ALM | 11.714% | 23.350% | 6.1517 | 1.6730 | 44.2 min | −1.592 to −1.309 pp |

Each evaluation covers 60,960 next-token predictions on 480 development passages. The [paired intervals](docs/EXPERIMENTS.md#paired-analysis) resample passages within language, holding seeds 101, 211 and 307 fixed. These results describe early next-token learning in this setup. Generation quality remains unmeasured and dedicated test outcomes remain sealed.

**Embedding ablation.** All 18 runs reached 500,480 and 1,000,960 tokens. At the latter checkpoint, LoRA reduced NLL by 0.224 for CE, 0.240 for ALM and 0.213 for common-prefix ULD. At 2,501,120 tokens only seed 101 CE and ALM finished with the frozen table alone. The [results page](https://ravisankarg.github.io/CausalBridge/#baselines) shows their individual scores and excludes that incomplete group from seed means and adapter comparisons. The original ordinal ULD diagnostic remains available for seed 101 at the first two checkpoints.

## Experiment resources

| Resource | Contents |
|---|---|
| [Architecture](bridge/model.py) and [design rationale](docs/IMPACT.md) | Fresh 12-block decoder, one read-only word matrix and tied LoRA |
| [CE and ALM](bridge/) · [ULD](ranked/) · [method audit](docs/BASELINES.md) | Training code, exact loss choices, prefix checks and GPU tests |
| [Experiment queue](campaign/) · [development evaluator](bridge/engine.py) · [paired analysis](campaign/paired.py) | Matched seeds, checkpoint recovery, multilingual scores and uncertainty |
| [Inputs](docs/DATA.md) · [dependencies](requirements.txt) · [reports](reports/) | Source fingerprints, environment and aggregate exports |
| [X-Token, SimCT and release checks](faithful/README.md) · [reference list](docs/METHODS.md) | Matched warm starts, objective tests, pinned sources and limits of the comparisons |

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
