# CausalBridge paper implementation audit

19 December 2026 · Local development only · [Charter](../CHARTER.md) · [Input contract](DATA.md) · [Earlier protocol](EXPERIMENTS.md)

The question is whether supervision from Gemma 3 270M improves the student over a matched control when their tokenizers differ. The decoder uses fresh causal blocks, a read-only multilingual MiniLM table and a decoder-only tied rank-8 update. The retrieval instance remains untouched. All losses, model operations, gradients, sampling and metrics use the local RTX 3050. File handling, text tokenization and discrete alignment bookkeeping run on the host. No blind evaluation is authorized.

The earlier sparse projection and four-choice experiments cannot establish how X-Token and SimCT perform. An algorithm transferred to this model pair and corpus also cannot establish reproduction of the authors' benchmarks. We track the equation, released source and transfer choices separately.

## Development results

The 19 December window closed with **56 new development evaluations**. The [interactive charts](https://ravisankarg.github.io/CausalBridge/#results) and [aggregate snapshot](recheck.json) also include ten previously reported CE controls. The 56 evaluations include checkpoints from the same learning curves. We average across seeds 101, 211 and 307 only when all three pairs are available.

Each seed uses the same 480 development passages, 48 per language. Excluding the first prediction gives 127 positions per passage and 60,960 per evaluation. Top-1 and top-5 accuracy use the student’s native vocabulary. NLL is negative log likelihood in nats per token. Bits per byte includes the first token. Lower values are better for both loss measures. See the [evaluation protocol](EXPERIMENTS.md).

### X-Token from fresh blocks

| Method | Top-1 at 500,480 | Top-1 at 1,000,960 | Top-1 at 2,501,120 | Top-5 at 2,501,120 | NLL at 2,501,120 | Bits/byte at 2,501,120 | Mean update time at 2,501,120 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched CE | 8.696% | 10.465% | 13.168% | 25.704% | 5.9327 | 1.6162 | 822.6 s |
| Learned P-KL | 8.348% | 10.266% | 12.873% | 25.147% | 5.9769 | 1.6215 | 1,851.5 s |
| Fixed P-KL | 8.169% | 10.126% | No runs | — | — | — | — |
| H-KL | 5.721% | 7.315% | 2 of 3 | — | — | — | — |

The largest complete four-way comparison is **1,000,960 targets**. Learning the sparse projection added 0.140 percentage points over the fixed map at this budget. Both used the same normalized product interpretation. The fixed projection still uses the trainable decoder adapter. Every arm here used rank-8 LoRA, so this series cannot estimate an interaction between LoRA and X-Token.

At 2,501,120 targets, learned P-KL trailed CE by 0.295 points and required 2.25× the update time. Its top-1 differences were −0.520, +0.023 and −0.389 points across the three seeds. H-KL finished at 9.736% for seed 101 and 9.564% for seed 211. Seed 307 stopped with 2,261,760 targets saved before the time limit. We exclude the partial group from means. Only seed 101 has an earlier CE control at 101,120 targets.

### Language differences

Each entry is learned P-KL minus CE at 2,501,120 targets. The first four columns of scores are top-1 differences in percentage points (pp). Negative NLL differences favor P-KL.

| Language | Seed 101 | Seed 211 | Seed 307 | Mean Δ top-1 | Mean Δ NLL |
|---|---:|---:|---:|---:|---:|
| English | +0.525 | +1.362 | +0.262 | +0.716 | −0.0178 |
| Spanish | +0.558 | +0.935 | +0.574 | +0.689 | −0.0343 |
| Korean | +0.049 | +0.016 | +0.509 | +0.191 | −0.0223 |
| Chinese | +0.131 | +0.541 | −0.246 | +0.142 | −0.0718 |
| Japanese | −0.164 | +0.656 | −0.443 | +0.016 | −0.0025 |
| Arabic | −0.427 | +0.066 | −0.295 | −0.219 | +0.0040 |
| Hindi | −1.476 | +0.262 | −0.377 | −0.530 | +0.1312 |
| Telugu | −0.902 | −0.755 | −0.869 | −0.842 | +0.1209 |
| Kannada | −0.869 | −0.853 | −1.509 | −1.077 | +0.1586 |
| Tamil | −2.625 | −2.001 | −1.493 | −2.040 | +0.1761 |

English, Spanish and Korean improved in every seed. Tamil, Kannada and Telugu declined in every seed. A useful follow-up would measure how much teacher probability mass the map covers in each language, compare tokens per byte and check teacher accuracy on the same text. These observations alone cannot distinguish those explanations.

### Matched warm starts

| Stage or branch | Top-1 | Top-5 | NLL | Bits/byte | Mean update time for this stage |
|---|---:|---:|---:|---:|---:|
| CE at 2,501,120 targets | 13.168% | 25.704% | 5.932665 | 1.616197 | 822.6 s |
| Supervised fine-tuning (SFT) | 13.208% | 25.752% | 5.930288 | 1.615523 | 33.9 s |
| SimpleOPD after SFT | 13.197% | 25.763% | 5.929002 | 1.615207 | 275.3 s |
| SimCT after SFT | 13.198% | 25.772% | 5.929011 | 1.615207 | 448.2 s |

Each seed has one CE parent, one supervised warm start and two alternative on-policy branches. Each later stage used 20 optimizer updates over two epochs of 640 prompts. Prompt order, warm weights and initial sampling state were matched. The student policies could generate different tokens after updating. Shared response generation added 273.3, 160.8 and 162.6 seconds for the three seeds. Update times exclude startup, checkpointing and development evaluation.

SimCT gained **0.0011 pp** over SimpleOPD, with −3, 0 and +5 correct predictions across seeds on the same passages. Its on-policy updates took 1.63× as long. The teacher mask retained 59,780 of 61,440 sampled positions. Both branches slightly reduced NLL and slightly lowered top-1 versus SFT. This short comparison provides no clear performance advantage for SimCT and cannot establish equivalence.

### Implementation diagnostics

Seed 101 at 500,480 targets provides a direct look at three implementation choices. These are single-seed checks. The ordinal ULD comparison can expose later text to one model.

| Implementation | Top-1 | Top-5 | NLL | Update time |
|---|---:|---:|---:|---:|
| Matched CE | 8.775% | 18.819% | 6.6987 | 164.3 s |
| Fixed P-KL, normalized product | 8.046% | 18.035% | 6.7563 | 526.9 s |
| NeMo P-KL, released merge | 8.243% | 18.360% | 6.7194 | 456.4 s |
| Earlier ALM, mean over chunks | 7.749% | 17.208% | 6.8725 | 532.1 s |
| ALM, Tokenkit denominator | 6.585% | 14.823% | 7.1147 | 565.9 s |
| Earlier ordinal ULD, shorter CE | 7.584% | 18.040% | 6.9803 | 717.9 s |
| Ordinal ULD, full CE | 7.717% | 18.179% | 6.9481 | 706.8 s |

**Scope.** We measured development next-token prediction under the local model and budget constraints. The earlier [paired intervals](EXPERIMENTS.md#paired-analysis) apply only to the earlier ALM and ULD campaign. These new contrasts have no paired confidence intervals. The language effects are exploratory. No generation-quality or blind test result is reported.

### Verify the snapshot

The [exporter](../reports/recheck.py) reads a fixed inventory of completed development markers and checks their matching checkpoint files, source fingerprints, attached controls, language coverage and macro scores. It compares CE against the [17 December snapshot](results.json) and calculates means on the local GPU. It exports only aggregate metrics, seed, method, budgets, stage times and aggregate sampling counts. The source logs, weights, generated responses and passage records stay private.

```bash
flock -n direct/run.lock ../CGQP/.venv/bin/python -B -m reports.recheck --check
```

This command verifies the snapshot on the original machine without starting a model. Omitting `--check` rebuilds the file. In [recheck.json](recheck.json), `rows` has 56 new records and ten matched CE controls. The `means` array includes only complete three-seed comparisons. Fresh runs use `targets`. Warm stages use `updates` within that stage. The 10-update on-policy rows also start from the completed 20-update SFT parent.

## How to read the runs

| Arm | Initial policy | Contrast |
|---|---|---|
| pkl | Fresh | X-Token P-KL with learned sparse rows versus CE |
| pkl_fixed | Fresh | Isolate learning the retained projection weights |
| hkl | Fresh | X-Token H-KL with a fixed common and uncommon partition versus CE |
| nemo-release | Fresh | Released P-KL merge on the same DP spans and frozen map, compare with pkl_fixed |
| alm-release | Fresh | Tokenkit chunk denominator versus the earlier mean over merged chunks |
| uld-release | Fresh | Full student CE versus shorter-sequence CE with the same ordinal ULD rule. Diagnostic only |
| sft | Matched 2,501,120-target CE | Two epochs on Gemma continuations |
| simple | Same SFT checkpoint as simct | Student rollouts with shared-token reverse KL |
| simct | Same SFT checkpoint as simple | Student rollouts with full rollout-level unit set, reverse KL and teacher mask |

The controls using authors' code isolate a stated implementation choice. They retain our split, model, optimizer and prefix safeguards. The one-seed controls are diagnostics. Compare on-policy arms with one another and with their common warm start. A cold-start CE run at a different budget cannot answer that question.

## X-Token

[Paper v2, sections 3 and 4, Algorithms 1 and 2 and Appendix B](https://arxiv.org/html/2605.21699v2) · [NeMo objective](https://github.com/NVIDIA-NeMo/RL/blob/200dc86e48e6688fec3456ed964e4d2bc46c4915/nemo_rl/algorithms/loss/loss_functions.py#L3129-L3300) · [NeMo primitives](https://github.com/NVIDIA-NeMo/RL/blob/200dc86e48e6688fec3456ed964e4d2bc46c4915/nemo_rl/algorithms/x_token/loss_utils.py) · [Local loss](../faithful/xtoken.py)

* Use global dynamic programming on the actual emitted UTF-8 bytes. Score exact matches +3, mismatches −3, gaps −1.5 and exact one-to-many or many-to-one matches +1.5 per constituent. Search every feasible combination length. Ties prefer the diagonal and then earlier combination starts. Omit native BOS from the text and retain its prediction. Discard gaps, unequal strings and unequal histories. Check the start and end of every retained span by decoding both prefixes. This extra equality requirement narrows supervision relative to accepting all DP diagonals. The 480 development passages yielded 49,047 retained pairs and 8,151 rejected two-sided proposals. The latter count excludes gaps.
* Compute a sparse map from all 250,002 student rows. Use pieces with their contextual whitespace marker retained because decoding a single XLM-R ID strips a leading space. Normalize space markers, newlines and byte fallback. No ambiguous GPT whitespace-punctuation stripping is needed on this SentencePiece pair. Map special BOS, pad, EOS and unknown by role. Restrict destinations to the teacher head's 262,144 logits. The tokenizer lists one additional ID. For remaining rows, encode the complete surface under Gemma, apply 0.9 × 0.1^i, keep four entries and normalize. Repeated destinations use the final assignment per Algorithm 2 line 11. Trainable rows use masked softmax logits. The projection optimizer uses AdamW at 0.01 without clipping or decay. No projection is used at inference.
* The text describes a normalized chain-rule merge without specifying a unique algorithm for hypothetical paths. Our explicit interpretation multiplies each candidate's probabilities across the observed autoregressive prefix states and normalizes across candidates. Sum logits first for numerical stability. For P-KL, select the same 8,192 teacher columns for the whole passage by maximum raw logit, keeping this selection fixed through tiling. Apply the sparse map to the entire student distribution. Normalize both sides on the retained teacher columns, then compute forward KL. Teacher entries without projected support remain in the loss with the released 1e-10 safeguard. Log teacher mass at zero projected probability. This is a finite approximation when mathematical forward KL would be infinite.
* H-KL uses positive top mappings, with maximum weight and then lowest student ID resolving collisions. Follow equations 1–3 with full-vocabulary normalization, common KL plus sorted L1 over the full uncommon tails, zero extended. This resolves an ambiguity about the 8K support in section 3.1 by using equation 2 for the full tails. The released relaxed GOLD configuration uses a threshold of 0.6 and a capped uncommon tail. Our H-KL is an equation-based transfer. Common mapping retained 10/20 one-digit, 10/200 two-digit and 0/719 three-digit student forms, counting forms with and without a leading space.
* Temperature 1. Add CE over every student target and scale KD by the detached CE/KD ratio per passage before accumulating five passages. Use the [matched CE optimizer](EXPERIMENTS.md) for the body, with 128 targets per passage. The paper's model families, training schedule, context, batch size and tasks differ.
* The [released projection](https://github.com/NVIDIA-NeMo/RL/blob/200dc86e48e6688fec3456ed964e4d2bc46c4915/nemo_rl/algorithms/x_token/loss_utils.py#L66-L96) is frozen. Its loss projects token probabilities first, then averages projected probabilities and teacher log probabilities independently within a span. The averaged teacher log scores need not exponentiate to a distribution of mass one. The pinned single-rank loss is exercised directly with an in-memory sparse map, identity reductions and a local log-softmax. The same four singleton chunks gave 1.715168 for both implementations. The multi-token fixture gave 1.480599 for NeMo and 1.954978 for our normalized product interpretation. The NeMo value and gradients also match an independent dense implementation of its own formula. These are fixture values, not training results.

## SimCT and SimpleOPD

[Paper v5, equations 6–9, Appendix C and Algorithm 1](https://arxiv.org/html/2605.07711v5) · [Author span implementation](https://github.com/sunjie279/SimCT/blob/cf0f33a0e6c967d4b74ea32b2dba12be01b73b9e/kdflow/algorithms/span_ctkd.py) · [Author RKL](https://github.com/sunjie279/SimCT/blob/cf0f33a0e6c967d4b74ea32b2dba12be01b73b9e/kdflow/loss/reverse_kl_div.py) · [Local scoring](../faithful/simct.py)

1. Replay the matched CE checkpoint before collecting responses. From new training documents after the first 19,540 in the seed's order, take up to 24 tokens as a lossless prompt. Draw eight Gemma continuations at temperature 0.6 and top-p 0.95. Keep a nonempty, round-tripping continuation with unchanged student prompt IDs. Choose the longest matching byte prefix of the document's true suffix, breaking ties by sample order. Replace failed prompts within language until each of ten languages contributes 64. Store the private response IDs and schedule locally. The paper uses 10,000 verified math and code responses. This transfer uses 640 multilingual prompts, a 16-token generation limit and a 129-position decoder. No claim about reasoning, code correctness or conversational quality follows.
2. Train only on response labels during SFT. Start SimpleOPD and SimCT from the exact same warm weights with reset optimizer, equal prompt order and identical initial sampling RNG. Each stage uses two epochs, AdamW with no decay, effective batch 64, 5% linear warmup and cosine decay. Peak rates are 2e-6 and 1e-6 respectively. BF16 model operations use FP32 losses. Each OPD step samples under that arm's current student. Sampled histories may diverge after updates. No CE term enters OPD.
3. Keep the actual sampled student path even if a later decode and re-encode would change token identities. Record that event. Tokenize its emitted text with Gemma. Check the entire decoded prefix before scoring every student position. Build minimal units from the shortest nonempty synchronized byte spans, deduplicate by surface and remove shared-token duplicates. Treat EOS by role exactly once. The student EOS string also occurs as Gemma literal ID 212. Raw overlap plus appending another EOS would count it twice. The resulting shared candidate set has 101,315 entries.
4. At every generated prefix, score all shared entries and all unique additional units found anywhere in the rollout. For each multi-token candidate, run each model on that prefix and the candidate's own preceding tokens, retaining all factors. Average the full-vocabulary log probabilities, then renormalize the candidate scores. The gradient runs through the entire student score and its normalization. SimCT masks positions when the teacher normalizer is below 0.5. Equality is retained. The sum of original probabilities over distinct represented teacher IDs is logged separately. SimpleOPD uses the shared set with no mask. Both minimize student-to-teacher KL, summed within a response and averaged over prompts.
5. The released span implementation uses segments and only the current segment's extra candidate. It averages raw logits for that candidate. Algorithm 1 specifies rollout-wide candidates and mean log probabilities. Keep this distinction when interpreting results. Test the reference virtual vocabulary, teacher normalizer and reverse KL separately. The main experiment follows Algorithm 1.

## Earlier baselines

[ALM paper](https://arxiv.org/abs/2503.20083) · [Tokenkit objective](https://github.com/bminixhofer/tokenkit/blob/bcacdef43fb01397ff562ed397bddf9c20273194/tokenkit/training/losses.py#L446-L495) · [ULD equation 4](https://arxiv.org/pdf/2402.12030) · [Released ULD loss](https://github.com/Nicolas-BZRD/llm-recipes/blob/ab6e79800d28a1820348d72fc43ad964bb51ac29/models/distillation_model.py#L65-L175)

Tokenkit computes the global chunk count by applying the merging matrix a second time to the already merged counts. With one passage and chunk size one, the denominator equals one plus the number of threshold cuts before the last occupied compacted column. The previous implementation divides by the number of retained spans. A factor common to all gradients can change the combined update even with normalized inverse-norm weighting. Check the scalar and the raw gradient against CUDA JAX on every four-span cut pattern. Keep the earlier decoded-prefix alignment and whitespace mask adapted to these tokenizers.

ULD equation 4 limits both terms to the shorter sequence. The released loss uses the student model's own CE, restricting only its sorted probability distance to the shorter answer length. Test the value and gradient for equal and unequal lengths, both padding directions and full vocabularies. Keep temperature 1 and coefficient 1.5. The ordinal comparison can expose later text to one model. Neither ordinal control is eligible for a causal quality claim. Our common-prefix ULD remains an adaptation.

See the [local run guide](../faithful/README.md) for source pins, evidence and continuation.

## Observed implementation checks

* The tied-head and restart tests in `bridge.checks` and `ranked.checks` passed on CUDA. Zero-weight KD matched the corresponding CE update, including Adam state. The read-only table and teacher remained frozen.
* The ALM source check ran Tokenkit's JAX function on CUDA, alongside PyTorch on the same device. The original four-span fixtures included two cases where the reference loss and gradient were 1.5× or 2× ours. The corrected denominator matched the reference loss and gradients on all 16 cut patterns. The largest elementwise gradient discrepancy was below 4 × 10⁻⁹ on these fixtures. This check covers the chunk objective. It does not test the entire distributed Tokenkit trainer.
* The ULD source check matched the released loss and gradients in four cases, including a 250,002 by 262,144 vocabulary pair. Shortening CE changed the result when the student had extra targets. Full CE remains the separate release control.
* For X-Token the learned projection matched a dense oracle for scalar loss, student gradients and retained-weight gradients, including repeated token IDs, empty destinations in teacher support and different position tile sizes. Full-vocabulary optimizer checks on real documents passed for the released NeMo loss, the ALM denominator control and the full-CE ULD control.
* The SimCT checks cover deduplication, a 12-token unit, reciprocal-mask equality and both sides of the threshold, zero masked gradients, and gradients through hypothetical continuations. The saved seed 101 SFT checkpoint reproduced every stored language score. On ten training prompts under that warm start, the sampled paths covered 160 positions. The paper implementation produced 27 additional units across the rollouts and retained 156 positions. SimpleOPD retained all 160. The released alignment returned 33 segments, with equal starting text on all 33 in this sample. Its reverse KL and gradients agreed with the local loss on identical virtual logits. This is an implementation check, not a head-to-head estimate of quality.

## Early seed 101 checks and the preliminary run

All scores below use the same 60,960 student prediction positions. Top-1 and top-5 are percentages. The two tables answer different questions. The archived local report is `local-runs/papers-03/summary.md`.

| From fresh blocks at 101,120 targets | Top-1 | Top-5 | NLL | Update seconds |
|---|---:|---:|---:|---:|
| Matched CE | 4.6768 | 11.8832 | 7.6542 | 33.2 |
| Original ALM mean | 4.0535 | 10.6053 | 7.8809 | 109.1 |
| Tokenkit denominator ALM | 3.7976 | 10.0082 | 8.0344 | 124.5 |
| Original ordinal ULD, shorter CE | 3.2874 | 11.2877 | 8.0806 | 144.3 |
| Released ordinal ULD, full CE | 4.0108 | 11.4879 | 7.9673 | 143.1 |
| NeMo P-KL, released loss on audited spans | 4.6719 | 12.3327 | 7.6723 | 92.1 |
| Learned P-KL, preliminary series 02 | 4.5653 | 11.9127 | 7.6891 | 91.0 |
| H-KL, corrected series 03 | 2.3852 | 9.0486 | 7.6815 | 139.3 |

The NeMo loss matched CE closely on top-1 (−0.00492 percentage points) and gained 0.44948 points on top-5. NLL was 0.01810 worse. Its top-1 deltas went in different directions, including +0.771 points for English, +0.541 for Kannada, −0.476 for Tamil and −0.837 for Chinese. This comparison changes both the map update policy and the merge relative to learned P-KL. Use the fixed-map control to isolate the merge.

Both ordinal ULD runs use 98,720 distance pairs. Restoring all 101,120 CE labels increased top-1 by 0.723 percentage points versus the shorter-CE version. It was still 0.666 points below matched CE. The change adds direct supervision and cannot be credited to better teacher transfer.

The matched Tokenkit denominator change lowered top-1 by 0.256 percentage points relative to the earlier ALM objective. Against CE it lost 0.879 points overall. Japanese gained 0.197 points while Chinese lost 1.919 and English lost 1.903. These seed 101 results are early development diagnostics. They establish neither a reliable language effect nor a general verdict on ALM.

The first P-KL checkpoint predates the head-width assertion. The H-KL attempt in that series failed before its first update. It has no score. Series 03 repeats P-KL independently. Its learning curves and matched three-seed results are the appropriate evidence for later comparisons.

| Warm-start preparation | Top-1 | Top-5 | NLL | Update seconds |
|---|---:|---:|---:|---:|
| CE at 2,501,120 targets | 13.3448 | 25.8973 | 5.9255 | 822.9 |
| Additional two epochs of SFT | 13.3743 | 25.9482 | 5.9234 | 56.0 |

Response generation took an additional 273.3 seconds. The 640 accepted responses contributed 18,298 training labels over both epochs. These scores precede the on-policy comparison.
