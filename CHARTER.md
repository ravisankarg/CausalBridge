# CausalBridge research charter

**19 December 2026 · Follow-up.** The [implementation audit and results](docs/RECHECK.md) cover X-Token from fresh blocks, SimCT and SimpleOPD from matched supervised checkpoints, and separate single-seed implementation checks. [Explore the results](https://ravisankarg.github.io/CausalBridge/#results).

**17 December 2026 · Development study.** The [initial protocol](docs/EXPERIMENTS.md) compares CE, ALM and common-prefix ULD. The paper's ordinal ULD is a separate diagnostic. See the [ALM and ULD results](https://ravisankarg.github.io/CausalBridge/#baselines). The previous [encoder conversion study](docs/DIRECT_V1.md) used pretrained blocks and was [stopped and archived](evidence/STOP.md). Dedicated test outcomes remain sealed.

## Research question

Can a small multilingual generator reuse a deployed retrieval encoder's frozen word table, adapt it with a decoder-only low-rank update, and learn from Gemma despite the different tokenizers? How much generation quality does each ingredient buy per additional byte and per unit of training time?

There are two separate inference instances. The retrieval encoder keeps its existing weights, bidirectional attention and pooling. Its inputs and computation are unchanged. It needs no retraining, retrieval benchmark, distillation loss or reindexing. The decoder owns its causal stack and LoRA factors. Neither instance invokes the other. The only shared model tensor is the read-only word table. Both use the original student token IDs. Gemma is a training-only teacher.

## Model contract

Let E be the frozen MiniLM word matrix with 250,002 rows and 384 columns. The decoder owns A of shape 250,002 × r and B of shape r × 384. The **tied decoder head** uses the same effective matrix E + sAB for input and output, with fixed scale s. Initialize one factor to zero and the other randomly so the initial update is zero and learning can start.

| Path | Computation |
|---|---|
| Retrieval | Original lookup E[token] followed by the untouched encoder and pooling |
| Generation input | E[token] + s A[token] B |
| Generation body | Fresh causal transformer blocks, independent positional mechanism and final normalization |
| Generation logits | For a row state h, compute h Eᵀ + s (h Bᵀ) Aᵀ |

The adapter belongs exclusively to generation. Never merge it into E. Apply the factors directly and avoid a persistent second vocabulary matrix. Exclude E from the optimizer and decoder checkpoint. Record its digest and the tokenizer revision in the decoder manifest. The decoder imports no encoder block, positional weights, pooler or masked-LM transform. It can run using E and its own weights alone.

The [pinned artifacts](docs/DATA.md) identify the source table for the study. Before claiming deployment savings, verify that the actual retrieval artifact and generator use the same table, row order, precision and compatible storage. Equal values in two separate allocations consume memory twice. Report shared on-disk bytes and measured resident bytes separately. The two inference paths can execute independently even when backed by one allocation.

## First model weight budget

The first screen uses width 384, 12 new blocks, standard multi-head causal attention, a two-matrix 1,536-wide feed-forward layer, rotary positions, two RMSNorm scales per block and one final scale. There are no biases, extra vocabulary head, or learned position table. Let d = 384 and V = 250,002.

| Component | Parameters | Incremental FP16 bytes |
|---|---:|---:|
| Existing E, reused unchanged | 96,000,768 | 0 if physically shared |
| Fresh body, 12 × (12d² + 2d) + d | 21,243,264 | 42,486,528 |
| Rank-8 embedding LoRA, r × (V + d) | 2,003,088 | 4,006,176 |
| **Decoder additions** | **23,246,352** | **46,492,704** |

E itself occupies 192,001,536 bytes at FP16. If the runtime makes a private FP16 copy, add that cost. These calculations describe weights only. Measure cache, activation, temporary logit buffers and peak memory separately. Tying saves storage. Each generated token still requires scoring the vocabulary.

## Experiments

### 1. Verify correctness on the local GPU

- Assert the frozen base storage is shared in the target runtime and excluded from gradients, optimizer state and serialized decoder weights. Verify its digest before and after a decoder update and reload. No retrieval forward pass is required.
- On a small CUDA fixture compare the factored lookup and logits with a materialized reference, including gradients from both uses of the tied adapter. Check both zero and nonzero deltas, no future-token leakage, label shifts, chunked vs full cross-entropy (CE), KD weight zero vs CE and optimizer restart parity. Verify dropout and data order.
- Check KL direction, student gradients, padding, UTF-8 boundary handling and exact decoded prefixes against small independent references. Confirm Gemma stays frozen. Resolve numerical discrepancies before evaluating methods.

### 2. Separate adaptation from teacher supervision

Keep the decoder initialization, data, training targets and optimizer comparable within each paired seed. Apply CE on all student targets from update one. Main KD arms add teacher supervision immediately. Start with ALM, then compare common-prefix ULD separately. Report auxiliary training costs and label the ordinal diagnostic explicitly.

| Shared table | CE | CE + cross-tokenizer KD |
|---|---|---|
| Frozen E with no adapter | Baseline | KD effect with fixed rows |
| Frozen E with decoder LoRA | Adapter effect without KD | Proposed combination |

**Main KD contrast** — Compare the proposed combination with the identical LoRA decoder trained using CE. Compare that gain with the KD gain without LoRA. An interaction would indicate that the adapter changes how useful KD is. A gain from LoRA alone does not establish a benefit from Gemma.

**Deployment controls** — Compare with a standalone causal model at the same incremental weight budget, counting its tokenizer and vocabulary table. Also compare with a private trainable table at the same body size to measure the quality cost of sharing. Use a row-permuted frozen table as a diagnostic for the value of the pretrained token geometry. Distinguish matching on bytes, data and wall time. Report bits per UTF-8 byte and generation metrics on identical text across tokenizers.

### 3. Evaluate distillation and diagnose failures

Follow the [method checklist](docs/METHODS.md) for X-Token and SimCT. Compare shared teacher head, dual-space KD and intermediate matching separately. Keep warm-start and on-policy comparisons distinct. Label all deviations. Legacy projection and four-choice scoring remain approximations.

Treat collapse and teacher timing as secondary questions. Record top-token concentration, entropy, advantage from correct vs shuffled prefixes, per-layer CE/KD gradient norms and cosine, clipping, teacher coverage and training throughput. A repeated argmax alone cannot establish loss of context. If instability appears, check CE and KD at paired learning rates and auxiliary coefficients before attributing it to tokenizer mismatch. Early-only vs late-only KD can be studied with the same number of teacher positions and no optimizer reset.

### 4. Confirm multilingual generation quality

- Keep the ten languages and frozen split indexes from [data provenance](docs/DATA.md). Use dev for diagnosis and selection. Keep prior test outcomes sealed. Freeze the new protocol, evaluation tasks, seeds, stopping rules, cost budgets, meaningful effect sizes and complete-cohort analysis before scoring any new held-out runs.
- Development checks at 101,120 and 500,480 student targets diagnose implementation and stability only. A target is one next token the decoder is trained to predict. These checkpoints cover 790 and 3,910 passages, respectively, across ten languages. Decide the main budget from learning curves for fresh blocks. The previous 10M milestone and runtime estimates do not establish convergence here.
- Use paired fresh seeds and a fixed teacher and student data order within each seed. Report each seed and language. Use paired document resampling stratified by language and describe seed variability separately. Never omit failed runs.
- Report multilingual NLL, bits per byte, native next-token accuracy, controlled generation quality, repetition, incremental package and runtime bytes, prefill and decoding latency, peak memory and training cost. Measure the full vocabulary projection and LoRA overhead. Define a real multilingual generation task and scoring rubric before making utility claims. Retrieval performance is outside scope.

## Operating constraints

Use the local NVIDIA laptop GPU exclusively for numerical experiments, training and evaluation. Host work covers data preparation, bookkeeping and reporting. Use one exclusive process, verify CUDA, AC and disk space, preserve optimizer, RNG and sampler state in atomic checkpoints, and keep outputs under ignored `local-runs/` paths. The legacy trainer stays retired. Use only explicitly authorized time windows and reviewed aggregate exports. See [decision criteria](docs/IMPACT.md).

**Completed windows.** The 17 and 19 December 2026 windows each ended at 18:00 IST. The first queue aimed to complete three paired seeds across CE, ALM and common-prefix ULD, first with rank-8 LoRA and then with the frozen table alone. The [schedule and evaluation protocol](docs/EXPERIMENTS.md) specify the order, paired estimates and cutoff rules. Time limits can leave partial groups. Physical sharing at deployment, controlled generation quality and the standalone budget control remain open.
