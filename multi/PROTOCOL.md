# Multilingual distillation with incompatible tokenizers

## Scope and provenance

This is a fixed-budget comparison of next-token prediction on short multilingual assistant utterances. The student is the rebuilt 117,891,474-parameter mMiniLMv2 L12 H384 XLM-R decoder. The earlier converted checkpoint described in conversation was unavailable. This run starts with the previous pilot's causal conversion, SHA256 e3cb0945db4d0a4bf382c74e202ce98e54f79bac725f64393a67a6ebc34b81d7. Its 256 English Open PerfectBlend updates precede this experiment. The tied word embedding matrix is frozen. The other student parameters, including all transformer blocks, are trainable. There is no separate encoder in this experiment. Gemma 3 270M base is frozen.

Only the local NVIDIA RTX 3050 Laptop GPU was used for neural training, inference, probe fitting and the bootstrap. PyTorch 2.8.0+cu128 and Transformers 4.56.2. BF16 autocast, FP32 student weights and fused AdamW, gradient norm clip 1. CPU activities include data preparation, tokenization, index construction, checkpoint I/O and reporting. The cloud results supplied in chat motivated additional controls. No cloud scores were pooled with local measurements.

## Population

MASSIVE v1.1 was read from the local original archive. SHA256 4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577. Use the dataset's CITATION.md and license in the archive when preparing a paper.

Each language supplies 1,536 official train, 64 dev and 256 official test utterances. Deterministic sampling with locale-specific shuffle, 4–16 student tokens, at most 31 teacher tokens after BOS, no student unknowns, lossless round trips after whitespace cleanup and at least two shared endpoints. Remove duplicate NFKC casefolded text globally in train, dev, test order. Assert disjoint source IDs across partitions. Language samples are not necessarily translations of one another. The test sample represents the eligible subset. Its length, token coverage and alignment filters can favor easier examples. This is a language modeling task on MASSIVE, not the official intent benchmark.

## Training schedule

1. The common baseline takes 1,024 CE updates at 0.0002 with one utterance per language per update (6,144 utterances). Dev performance was still improving. The checkpoint was fixed by update count. There is no test-based early stopping.
2. Reverse readout calibration uses 512 six-example batches from the same warm-up set, with two shared positions sampled per utterance. Layer normalization, linear map from 640 to 384, layer normalization, then the frozen student vocabulary table. Fit by ground-truth CE at 0.002. The map is frozen for KD. The detached vocabulary bias tracks the current student. The lexical count table and same-language candidate pool also come from warm-up.
3. Each arm takes 256 more updates at 0.00005 on 1,536 new utterances, balanced across languages. For each of 17, 29 and 43 the per-language pool of 512 is sampled without replacement for 256 draws. Data order, dropout seeds and initialization are paired across arms. Different seeds can reuse training items. Per run the student sees 7,680 multilingual training examples. Each arm sees 24 times as many examples as the original local 64-example ablation. The common initialization is shared across seeds.
4. Every arm includes full next-token CE including the first token. Each added term has weight 0.2. Two eligible states per utterance are sampled for distillation except the candidate arm. Sampling uses the same rule and random seed across methods. Carry and exact pools can select different states. Auxiliary weight and compute therefore vary. The controls estimate the result of these training recipes at equal student updates. They cannot isolate every mechanism from loss scaling, auxiliary supervision or additional compute.

## Loss dictionary

* ce continues next-token training.
* reverse matches the calibrated teacher readout in the student vocabulary. shared maps final student states into the frozen Gemma head. dual uses both KL losses. The uncalibrated upward bridge is learned jointly.
* dual_mid adds cosine matching between projected student layer 6 and teacher layer 9. hidden isolates this cosine term on exact endpoints. This is an intermediate-state control inspired by the supplied cloud experiment.
* carry_dual and carry_dual_mid use the latest shared character endpoint for unmatched student states, including BOS fallback. hybrid_mid uses carry only for intermediate matching. These are adaptations of [HeteroFold](https://arxiv.org/abs/2609.32259) alignment and [DSKD](https://aclanthology.org/2024.emnlp-main.1010/). An earlier teacher prefix is causal but may be missing information observed by the student.
* overlap computes forward KL on all common token strings excluding special tokens, with independent renormalization inside that support. Unrestricted teacher probability mass on this support is measured before renormalization. Identical token strings need not have the same contextual decoding in both tokenizers.
* lexical takes the teacher top 32 and maps exact strings or the most frequent observed correspondence to student IDs, normalizing by retained mass across the minibatch. project maps student probabilities into teacher space using matching strings or a decaying weighted mixture of up to four subpieces, and matches reachable teacher top-8192 entries. This [X-Token](https://arxiv.org/abs/2605.21699) variant omits chunk probability merging.
* candidate samples a common prefix and four continuations including the observed unit and three same-language alternatives. Both tokenizers must preserve the prefix and round-trip each continuation. Forward KL uses mean autoregressive log probabilities, one decision per eligible example. This is an offline [SimCT](https://arxiv.org/abs/2605.07711) variant.

## Measurement

All methods use the native student head at inference. Main accuracy counts teacher-forced student next-token argmax hits after at least one real token. Exclude BOS prediction of the first token, padding and EOS. Per-language rates pool positions. Average languages equally, then average seeds. Report NLL in natural logs on the same positions. metrics.csv also includes first-token-inclusive results. Paired bootstrap resamples original source IDs jointly across languages, 5,000 draws, conditional on these three seeds. The intervals are exploratory and lack multiplicity correction. No independent replication corpus or generation benchmark has been evaluated. Two additional comparisons (overlap and hidden) were specified from the user-provided cloud summary while the initial runs were in progress.

Additional seed-17 diagnostics use reloaded retained checkpoints. boundaries.csv splits eligible positions by shared vs unmatched endpoint. The calibrated teacher readout is evaluated only on shared states. Probes use frozen final student states and identical supervised linear classifiers, one for untyped BIO slot spans and one for intent from the last token. Standardize with training data and fit for eight epochs at 0.003, batch size 512 and probe seed 121. Span scoring excludes utterances for which normalized annotations cannot be matched to exact token boundaries, removes whitespace for matching and treats an isolated I as a span start. The check requires both ends of each span to match. Intent scoring includes all test examples. Neither probe measures free generation or retrieval QA. They use a single training seed and are exploratory.

## Reproduction

From the project directory, run these sequentially with the original local cache and conversion.pt available.

    ../CGQP/.venv/bin/python -u multilingual.py
    ../CGQP/.venv/bin/python multi_report.py
    ../CGQP/.venv/bin/python -u multi_verify.py
    ../CGQP/.venv/bin/python -u multi_probe.py

Existing JSON files are reused. For a new run create a fresh sibling directory with the four scripts, conversion.pt and an empty multi directory. Model sources are pinned by local HF revision prefix. The original run used separate invocations for warm-up, 11 initial arms and two additional arms. Checkpoints store trainable weights only and require the base encoder table. Warm-up saves optimizer and parameters every 128 steps, arms at midpoint. The completed arm JSON records raw per-example test counts and NLL sums in the same order as multi/data.json. Keep the dataset local when sharing the code.

To regenerate the adjusted intervals, figure and diagnostic tables after evaluation, run the following commands.

    ../CGQP/.venv/bin/python multi_adjust.py
    ../CGQP/.venv/bin/python multi_chart.py
    ../CGQP/.venv/bin/python multi_summary.py
