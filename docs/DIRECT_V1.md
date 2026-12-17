# Archived research charter for direct v1

This plan ended on 17 December 2026. See the [stop record](../evidence/STOP.md) and [active charter](../CHARTER.md).

## Question and estimand

For a pretrained multilingual encoder with causal attention, which teacher signal most improves next-token learning per student token? How does that improvement change when training cost and tokenizer mismatch are considered?

The estimand is the paired difference from continued next-token cross-entropy (CE) starting from the **same original weights**. Conversion and distillation happen together. Conclusions about an already converged decoder, arbitrary teacher families or standalone label-free training require different experiments. No gain is presumed for the proposed hybrid.

This is a design record for a running experiment. It is not a third-party preregistration. The earlier pilots informed method selection. All initial direct runs using unverified character offsets were excluded before comparison.

## Hypotheses and controls

1. Teacher supervision may reduce tokens to reach a given development NLL. At fixed tokens the advantage may disappear at fixed wall time.
2. Exact shared support may capture substantial probability mass yet leave important alternatives unsupervised. Compare overlap, sparse projection and continuation scoring.
3. Upward and downward transfer can behave differently. Test each alone before interpreting dual-space losses.
4. Carrying the last shared prefix may help when direct matches are sparse. A carried state is causal and potentially stale. The full hybrid changes several factors jointly, so a hybrid gain cannot be attributed to alignment alone.
5. A within-language teacher shuffle controls for the effect of the additional distributional loss in the overlap method. This is a negative control specific to that method.

## Experimental contract

- Load the same pinned pretrained weights at token zero in every arm. No historical converted checkpoint was available. No pilot checkpoint, LoRA or pretrained KD adapter enters the direct study.
- Keep teacher, student tokenizer, vocabulary and frozen tied word matrix fixed. The standalone encoder path has not been tested. Do not claim an end-to-end encoder-decoder deployment.
- The teacher is frozen in evaluation mode. No teacher generation or data upload. Use only the laptop NVIDIA GPU for numerical experiments. Host work covers data parsing, tokenization, scheduling, storage and reporting.
- One 128-target document per AdamW step. No packing across documents. BF16 autocast, FP32 student parameters, fixed learning rates 0.0002 for student and 0.001 for bridges, AdamW default betas and weight decay, separate norm clips of 1. No LR warm-up. Training CE scores all 128 positions including the first token, with no EOS. Student dropout seeds and data order match across arms within a seed.
- Seeds 17, 29 and 43 vary order, dropout, sampled positions and map initialization. They share the same pretrained student, examples within each tranche and evaluation data. A seed is not a new pretrained model.
- Each KD recipe adds 0.2 times the mean of its student-facing auxiliary losses. Use 32 selected states per document except continuation scoring. If a document has fewer eligible states, sample with replacement. Different losses need not have equal gradient norms or compute.
- Reverse maps learn **online** using CE against labels at sampled positions. Their target distributions are detached before the step. No reverse calibration gradients enter the student. This adds a supervised fitting cost. No separately trained readout is imported.

## Arms

| ID | Key | Signal beyond CE |
|---|---|---|
| E0 | ce | None |
| E1 | overlap | Forward KL over 101,311 shared non-special strings. Renormalize both models on this support. |
| E2 | project | Sparse student-to-teacher map. Exact strings or four re-tokenized pieces with geometric decay 0.1. Match reachable entries of teacher top 8,192. |
| E3 | candidate | One shared prefix, observed continuation and three alternatives from the same document. Use forward KL over mean autoregressive log scores. Fall back to CE when no valid set exists. |
| E4 | hidden | Cosine loss from student layer 6 to teacher layer 9 after projection |
| E5 | shared | Student final representation projected into the frozen Gemma head, full teacher-space KL |
| E6 | reverse | Frozen teacher state passed through an online student-space readout, full student-space KL |
| E7 | dual | Mean of shared and reverse on common endpoints |
| E8 | hybrid | Mean of shared, reverse and hidden on exact or carried endpoints. A carry uses the latest prior shared endpoint, or BOS before the first. |
| E9 | shuffled | E1 with teacher positions from the next distinct document in the same language and tranche, circularly permuted |

These are controlled adaptations. [X-Token](https://arxiv.org/abs/2605.21699) includes chunk merging that E2 omits. [SimCT](https://arxiv.org/abs/2605.07711) studies on-policy learning while E3 is offline. [DSKD](https://aclanthology.org/2024.emnlp-main.1010/) motivates E7. [HeteroFold](https://arxiv.org/abs/2609.32259) concerns cache transfer. E8 borrows its alignment idea only. [DWA-KD](https://aclanthology.org/2026.findings-eacl.181/) is relevant prior work for any novelty argument.

## Budgets and measurement

| Nominal targets | Realized targets per arm per seed |
|---|---|
| 0, 100k, 500k, 1M | 0, 101120, 500480, 1000960 |
| 2.5M, 5M, 10M | 2501120, 5000960, 10000640 |
| 25M, 50M | 25000960, 50000640 |

Each checkpoint rounds up to a cycle of ten documents. Complete all arms at a milestone before advancing. The runner completes the entire trajectory for a seed before moving to the next seed. Extension steps reuse the previous optimizer and data cursor. The full schedule is approximately 1.5 billion student targets across runs. Earlier milestones are included.

**Primary endpoint** — language-macro student top-1 accuracy difference versus CE at 10,000,640 targets on the fixed test split. Report percentage points, each seed and language, then the paired mean. Use two-sided paired document resampling stratified by language with seeds held together. Correct the nine comparisons to CE for multiple testing. Report training-seed variation separately. Three seeds cannot establish population-level stability.

Secondary endpoints include NLL, perplexity, top-5, top-10, bits per byte (BPB), throughput, peak GPU allocation, intent accuracy and exact typed span F1. Next-token scores drop the first token and padding. BPB uses the full normalized text including the first token. Compare teachers and students through BPB on identical text. Their native token accuracy and perplexity are not directly comparable.

- Development has 480 documents and 60,960 scored student positions. Evaluate every milestone. Test has 10,240 documents and 1,300,480 scored student positions. Evaluate only at the primary and 50M gates. Keep test outcomes out of tuning, selection and restart decisions. Report the 50M extension separately.
- For learning speed report the first observed development checkpoint at or below NLL 9, 8 and 7, and the previous checkpoint bracket. Mark unreached thresholds as censored. These coarse checkpoints cannot establish exact crossing times.
- Report training-loop seconds separately from setup, mapping, checkpointing and evaluation. Processing time includes document reads and tokenizer overhead. Compare only overlapping observed time ranges. Equal tokens do not imply equal GPU cost. Dedicated fixed-time reruns would strengthen a compute-efficiency claim.
- Probes fit the same fresh linear heads on frozen final-layer features. Average token states for intent. Predict typed BIO slots per token with strict start, end and type matching. Report coverage of representable annotations. The historical pilot used a different untyped probe.
- The current pipeline does not score open-ended generation, retrieval, QA, native-device latency or general multilingual retention. The cold causal probe is a reference for changes in features. A bidirectional encoder control, independent test corpus and generation study are still needed for wider claims.

## Interpretation and stop rules

Treat a small top-1 gain, higher compute, degraded downstream scores or disagreement across seeds as a tradeoff. Do not infer novelty from combining published ideas. Preserve all methods including negative outcomes. A result is suitable for a paper only after the planned paired runs, failure accounting, independent replication and an assessment of the practical size of observed gains. No universal minimum effect is assumed.

A changed loss, data filter, model hash or causal alignment invalidates paired restart equivalence. Stop and isolate affected artifacts. Start a new study version from the same original encoder rather than silently mixing checkpoints. Never substitute training-fit metrics for held-out evidence.
