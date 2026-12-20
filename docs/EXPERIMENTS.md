# Development experiments on the shared word table

[Interactive scores](https://ravisankarg.github.io/CausalBridge/#baselines) · [Aggregate JSON](results.json) · [Charter](../CHARTER.md) · [Input versions](DATA.md) · [Alignment audit](BASELINES.md)

## Question and controls

Does a frozen Gemma 3 270M improve a **new** causal decoder that borrows the vocabulary of an existing multilingual MiniLM encoder? Compare each loss with a CE control trained from the same initialization on the same text. Repeat with the decoder's rank-8 embedding adapter removed to estimate how the teacher effect changes. The encoder stays outside the experiment. The student uses its native tied readout throughout training and evaluation. There is no inference-time teacher.

| Method in the JSON | Training objective | Role |
|---|---|---|
| `ce` | Full-vocabulary next-token cross-entropy on 128 labels per passage | Matched control |
| `alm` | CE and [Approximate Likelihood Matching](BASELINES.md), with per-passage GradMag balancing | Published method transferred to this setting |
| `uld_prefix` | CE and sorted-probability ULD at identical decoded prefixes | Our common-prefix adaptation |
| `uld_ordinal` | Truncate both losses at the shorter token sequence and pair predictions by index | Published positional rule, diagnostic only |

ALM and ULD use the teacher from the first update. No warm start. The [decoder](../bridge/model.py) has 12 new 384-wide blocks, RoPE, RMSNorm, 12 attention heads and 1,536-wide GELU feed-forward layers. With LoRA it learns 23,246,352 parameters. Without LoRA it learns 21,243,264. The 96,000,768 table parameters remain frozen in both. The models run locally with BF16 autocast and FP32 loss calculations. Five passages per AdamW update, no weight decay, gradient norm clipped to 1, learning rate ramps to 0.0003 over 32 updates and stays there. See the [engine](../bridge/engine.py).

### ULD implementation

We transfer the loss from [Boizard et al., Eqs. 4 and 5](https://arxiv.org/pdf/2402.12030) to this architecture and corpus. For each prediction, softmax the complete logit vectors in FP32 at temperature 1, sort each in descending order, pad the smaller vector with zeros, and sum absolute differences by rank. The [implementation](../ranked/loss.py) tiles **positions** in groups of 32, keeping every vocabulary entry. The per-passage objective is mean CE plus 1.5 times mean distance. This matches probability concentration without identifying which word each rank represents. The training data, batch size and starting point differ from the original paper.

For ordinal ULD we include BOS and compare through the last prediction available on both sides. Teacher and student can have consumed different text. The common-prefix variant begins with BOS, uses equal decoded byte endpoints and drops the terminal endpoint, which has no next label. It keeps every CE label. The [position audit](../ranked/audit.py) independently decodes both sides of each common training prefix in the initial screen.

| Seed 101, 3,910 training passages | Student tokens read | CE labels | ULD pairs |
|---|---:|---:|---:|
| Ordinal | 500,480 | 487,819 | 487,819 |
| Common prefix | 500,480 | 500,480 | 430,605 |

These variants change two things, alignment and label coverage. Their difference cannot isolate alignment. The main analysis excludes ordinal ULD. Distances are exact over the available model outputs at the selected positions. No upstream benchmark reproduction is claimed.

## Measurement and interpretation

All primary curves use the same 48 development passages per language across English, Spanish, Hindi, Tamil, Arabic, Japanese, Korean, Kannada, Telugu and Chinese. The [evaluator](../bridge/engine.py) scores the saved student in evaluation mode and checks the frozen table against the pinned source. Each target is one next student token. Each language has 6,096 scored positions after excluding the first target per passage.

- **Top-1 and top-5** are the percentage of true tokens at rank one or among the five highest logits. The native vocabulary is identical across these students.
- **NLL** is mean negative log probability in nats over the same 60,960 positions. **BPB** sums the negative log probabilities including the first target, divides by the language's total UTF-8 bytes and by ln(2). Language means have equal weight.
- **Update seconds** accumulate the synchronized training loop including data reads and any teacher work. Startup, checkpointing, scoring and pauses are outside this measure. Equal training tokens can cost different amounts of time. A true equal-time comparison needs a separate budget.
- **Diversity** in the JSON includes the count of distinct top predictions and the percentage accounted for by the most common prediction. These are diagnostics. All scores are teacher-forced. Generation utility, deployment memory and speed need separate measurements.

The [schedule](../campaign/plan.py) uses seeds 101, 211 and 307 with matched data and initialization within each seed. Each larger checkpoint continues the previous model with optimizer, CUDA RNG, sampler cursor and counters intact. Seed 101 with LoRA inherits the original 500,480-token runs after a replay check. The two other seeds start from scratch. For the frozen-only ablation we construct the same decoder before removing the adapter so the body has the same initialization.

| Checkpoint per run | Passages | Updates |
|---:|---:|---:|
| 101,120 | 790 | 158 |
| 500,480 | 3,910 | 782 |
| 1,000,960 | 7,820 | 1,564 |
| 2,501,120 | 19,540 | 3,908 |
| 5,000,960 | 39,070 | 7,814 |
| 10,000,640 | 78,130 | 15,626 |

The first checkpoint is an engineering check only for seed 101 with LoRA. At each subsequent budget, the queue prioritizes all three methods and seeds with LoRA, followed by the same grid without it. Bigger budgets are conditional on time. The wall-clock stop can leave a partial grid. The site reports only completed evaluations and offers seed means only for complete sets of nine matched scores. Each checkpoint is another observation of the same run.

### Paired analysis

For a complete grid of nine, the [secondary replay](../campaign/paired.py) reopens the checkpoints on CUDA, reproduces each language's top-1, top-5 and NLL, and checks whether correct contexts help. Within each language, cyclically rotate whole target sequences by one passage. Reuse the same prediction logits at the same positions. Report true minus mismatched accuracy and mismatched minus true NLL. A positive gap suggests useful dependence on the preceding text. This diagnostic does not measure free generation.

For native scores, compute paired differences within seed and passage. Hold the three seeds together and resample 48 passages with replacement per language, 2,000 times using CUDA seed 12317. Report the 2.5th and 97.5th percentiles and the three seed scores separately. The intervals describe document uncertainty conditional on those seeds. The mismatch diagnostic couples neighboring passages and gets no interval. For the interaction, subtract the KD gain with fixed embeddings from the KD gain with LoRA. Report top-1 differences in percentage points. For NLL a negative difference favors the first method.

These are exploratory development comparisons with repeated access to the same passages. A broad claim requires more training, method-specific tuning with fair search budgets, a controlled generation task and a frozen confirmatory protocol. Dedicated test outcomes remain sealed.

## Reproducing on the authorized laptop

Use the repository root. The default launchers target a Linux user session with systemd, AC power and the existing Python 3.10.22 environment. [Dependencies](../requirements.txt) include PyTorch 2.8.0+cu128 and Transformers 4.56.2. [Data and cache instructions](DATA.md) describe the exact external inputs. Git alone cannot recreate the corpus. No model, original article or optimizer file is distributed.

**Static checks** work in a clean checkout with Python 3.10 or later.

```bash
python3 -B -m unittest discover -s tests -v
python3 -m http.server 8123 --bind 127.0.0.1 --directory docs
```

**Local inputs** require the exact pinned assets. Check [the handoff](../AGENTS.md) first. Only when the GPU is idle, verify the environment and corpus. The shared preflight also checks for the legacy MASSIVE archive. This study trains only on the indexed multilingual corpus. On an isolated new checkout with those original inputs, generate missing indexes with `direct/index.py` followed by `direct/corpus.py`. The legacy probe index is unnecessary for these experiments.

```bash
py=../CGQP/.venv/bin/python
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
flock -n direct/run.lock "$py" -B direct/preflight.py --cuda --hash-corpus
grep -v 'probe_inputs' evidence/inputs.sha256 | sha256sum -c -
umask 077
mkdir -p local-runs/{shared-01,uld-01}
"$py" -B -m bridge.data
"$py" -Bu -m bridge.checks
bash bridge/start.sh
```

The first service runs ALM and CE sequentially. Wait for its successful exit and `local-runs/shared-01/complete.json`. Keep the same environment for ULD.

```bash
"$py" -B -m ranked.audit
"$py" -Bu -m ranked.checks
bash ranked/start.sh
```

The [ALM checks](../bridge/checks.py) cover tied readout gradients, prefix masking, optimizer parity and restart. The [ULD checks](../ranked/checks.py) cover exhaustive small assignments, sorted-probability gradients, permutation, padding, both position rules, λ = 0 against the corresponding CE loss, Adam moments and nonzero restart. Both verify the frozen table. The initial screens compare step-zero language metrics with CE.

The [day launcher](../campaign/start.sh) accepts an absolute ISO timestamp with an explicit UTC offset. It can queue behind the ULD service. The 17 December 2026 run uses the deadline below. The example expires at that time. For a new authorized window pass the corresponding cutoff.

```bash
bash campaign/start.sh '2026-12-17T18:00:00+05:30'
```

All stages share one advisory lock. The day trainer waits on power or cooling and requires at least 5 GB free. It saves after the first update, every 100 updates, at evaluation points and on a graceful stop. The two initial screens save every 50 updates. A progress message can lead the durable checkpoint. The day trainer reserves 35 seconds to save and exit. Its systemd runtime limit also bounds the process. Reuse the same launcher and exact source for an authorized resume. A new protocol needs separate output paths.

## Inspecting and exporting evidence

```bash
python3 -B reports/shared.py
python3 -B -m reports.day
python3 -B -m reports.aggregate
```

The first two commands read local records. The third regenerates [results.json](results.json) for a reviewed site update. It checks method, checkpoint, seed, source identity, ten-language coverage and consistency of macro scores. The `rows` array contains only completed development evaluations. The optional `doc95` array contains lower and upper bounds for each method minus CE at a completed three-seed checkpoint. Top-1 and top-5 differences use percentage points and NLL differences use nats. The exporter verifies each seed's difference against the paired replay before releasing the interval. The seed range on the site is calculated independently from the three observed differences. No command here publishes files. The archived [direct study](../evidence/STOP.md) used different blocks, controls and budgets. Keep its evidence separate.
