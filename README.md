# CausalBridge

**Can a teacher with a different tokenizer accelerate the conversion of a multilingual encoder into a causal language model?**

CausalBridge compares frozen Gemma 3 270M base with the same mMiniLMv2 student under ten training recipes. The student keeps its own tokenizer, original masked-LM transform and frozen tied vocabulary matrix. We change the attention mask and train on next-token prediction from the first update. There is no separate causal pretraining stage, pretrained bridge or teacher at student inference.

[Research charter](CHARTER.md) · [Agent handoff](AGENTS.md) · [Reproduction](docs/RUNBOOK.md) · [Data](docs/DATA.md) · [Evidence](evidence/README.md)

## First development checkpoint

All ten arms completed 101,120 student targets for seed 17. Dual-space KD reached 4.618% top-1 accuracy and CE reached 4.021%. Seven methods, including the hybrid, each selected a single token throughout a 5,080-position replay subset. The study continues. Read [the diagnostic and full table](evidence/FIRST_GATE.md) before interpreting these scores.

## Study design

| Dimension | Direct study |
|---|---|
| Teacher | [Gemma 3 270M base](https://huggingface.co/google/gemma-3-270m), 268,098,176 parameters, hidden width 640 |
| Student | [mMiniLMv2 L12 H384 distilled from XLM-R Large](https://huggingface.co/nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large), 117,891,474 parameters, width 384 |
| Starting point | Same pretrained encoder in causal mode, including its native readout. Frozen tied word table. All 12 blocks train. |
| Languages | English, Spanish, Hindi, Tamil, Arabic, Japanese, Korean, Kannada, Telugu, Chinese |
| Budget | Primary 10M student tokens per arm and seed. Extension to 25M and 50M. Three paired seeds. |
| Evaluation | Ten-language development curves, fixed test gates, bits per UTF-8 byte, top-k accuracy, intent and typed slot probes |
| Hardware | One local NVIDIA laptop GPU, 4 GiB VRAM. BF16 autocast, full-vocabulary CE in chunks. No CPU fallback. |

The chart below describes **training**. A deployed student only needs its own decoder and head.

```mermaid
flowchart LR
  X[Same text] --> A[MiniLM tokenizer]
  X --> B[Gemma tokenizer]
  A --> S[Causal MiniLM]
  B --> T[Frozen Gemma]
  S --> CE[Full vocabulary CE]
  T --> D[Selected distillation loss]
  S --> D
  A --> P[Decoded prefix alignment]
  B --> P
  P --> D
  CE --> U[Student update]
  D --> U
```

## Working with this repository

The current research lives in [direct/](direct). The run uses local, separately provisioned data and model files. A clean clone contains source, protocols, tests, aggregate evidence and hashes. It cannot recover a running optimizer or reconstruct the private 38.75 GB input from Git alone.

For an existing laptop run, read [AGENTS.md](AGENTS.md) **before starting a process**. To check the committed contracts in a clean clone, run the following command with Python 3.10 or later.

```bash
python3 -m unittest discover -s tests -v
```

Numerical work, including benchmarks and probe fitting, requires the local CUDA setup. No hosted runner launches training. Use the [runbook](docs/RUNBOOK.md) for the remaining integration and GPU checks.

## Prior work in this workspace

| Stage | Evidence | Interpretation |
|---|---|---|
| English feasibility pilot | [Setup](PILOT.md), [development metrics](results.md) | Short prompted-text experiment with causal warm-up |
| Six-language MASSIVE pilot | [Protocol](multi/PROTOCOL.md), [per-seed records](multi/metrics.csv), [report](multi/README.md) | Small exploratory study with a warmed student |
| Direct ten-language study | [Evidence and status](evidence/README.md) | Fresh zero-warm-up comparison with stricter alignment checks |

**Historical caveat.** Offset-based prefix alignment can accidentally give the teacher future text. We found this in the first direct attempt. Its runs were discarded. Both previous pilots also used offsets and have not been revalidated under the stricter rule. Their scores are historical diagnostics only. See [the audit](docs/ALIGNMENT.md).
