# Cross-tokenizer distillation on a rebuilt mMiniLMv2 decoder

> Historical pilot. See the [alignment audit](docs/ALIGNMENT.md). The current workflow is documented in [README.md](README.md).

Research pilot on one local RTX 3050 Laptop GPU (4 GB). All training, model inference, scoring and bootstrap calculations use CUDA. CPU work includes tokenization, alignment metadata, text filtering, loading weights and file I/O.

## Baseline and reproduction

The previous converted checkpoint could not be located. The source archive and HF config describe an encoder. FOLM is a retriever and the local diffusion checkpoint uses Granite. This experiment converts nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large from scratch with its native masked LM transform, causal attention and tied, frozen word embeddings. Only the decoder is instantiated. A separate encoder and its downstream behavior are untested. The shared table can be reused unchanged. Student 117,891,474 parameters, teacher google/gemma-3-270m base 268,098,176. The teacher stays frozen. No chat template.

Run from this directory in the existing local environment, Transformers 4.56.2.

    ../CGQP/.venv/bin/python -u pilot.py
    ../CGQP/.venv/bin/python -u pilot.py extra
    ../CGQP/.venv/bin/python report.py

Use a clean sibling directory containing the four Python files for a fresh run. Existing checkpoints and completed JSON files are reused by filename. The .pt files are partial state dictionaries with complete trainable student weights, except readout.pt which contains the auxiliary map. Load the original safetensors and tie weights as in pilot.py, then load conversion.pt or any 17-*.pt with strict=False. Only seed 17 weights were retained for space. No optimizer resume midway through an arm. No inference-time teacher, projection or candidate search is needed.

Local HF revisions are pinned by prefix in pilot.py. Data come from the first cached [Open PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) shard in ../diffusion. The first 640 distinct eligible ASCII prompt prefixes are whitespace-normalized, limited to 22 words and required to round-trip under both tokenizers. Seed 41 shuffles into 64 development prompts, 256 conversion prompts and 320 available training prompts. Serialized sample SHA256 9592c127f59abd8d6ebe4b6da01bc4b5a8aa9bf9b87358af8457a014e8f859c9. Exact prefix deduplication cannot exclude template or semantic overlap. No test split was scored.

Cold development NLL was 12.42411. After 256 one-prompt causal updates at 1e-4 it was 11.16857. The fixed conversion is the starting point for every arm. Each seed draws 64 prompts without replacement and reuses the order and dropout seeds across arms. BF16 autocast with FP32 student parameters, fused AdamW at 5e-5, norm clip 1. All arms include native full-vocabulary next-token CE. Each added loss has coefficient 0.2, so total auxiliary weight differs. No temperature tuning. Wall time is not matched. See [results](results.md) and per-seed JSON with per-prompt summed NLL, correct count and token count.

## What each comparison measures

* ce is continued causal training. lexical takes the teacher top 32, maps exact token strings or uses the most frequent warm-up continuation correspondence, and normalizes retained mass across the prompt. This is a heuristic.
* project follows the [X-Token](https://arxiv.org/abs/2605.21699) student-to-teacher projection direction. Exact pieces or up to four re-tokenized pieces with geometric decay 0.1 form a sparse row-stochastic matrix. KL is restricted to reachable teacher top-8192 entries at shared boundaries. This omits the paper's chain-rule chunk merge and uses a simplified string canonicalization.
* candidate uses [SimCT](https://arxiv.org/abs/2605.07711) style mean autoregressive log scores of the same literal continuations under both tokenizers. It uses a single three-word prefix and four candidates per example, including a reference and fixed distractors. This offline approximation lacks on-policy rollouts and adaptive candidate construction.
* shared maps the student final state into the frozen teacher head for full teacher-vocabulary KL. reverse uses a frozen teacher-to-student readout fitted by CE on the conversion prompts, followed by KL on the student's own logits. dual uses both. The reverse map uses frozen student word weights and the current detached student bias. This adapts [DSKD](https://aclanthology.org/2024.emnlp-main.1010/) with explicit alignment. [DWA-KD](https://aclanthology.org/2026.findings-eacl.181/) already combines alignment and dual-space weighting, so that combination alone is insufficient for a novelty claim.
* mid adds cosine loss between projected student layer 6 and teacher layer 9. carry uses the [HeteroFold](https://arxiv.org/abs/2609.32259) latest preceding shared character endpoint, with BOS fallback. This borrows token alignment from KV transfer. It does not transfer caches. Exact matches cover 7688/9102 eligible positions across the training pool. hybrid_mid restricts both KL terms to identical endpoints and carries only intermediate states. The code checks endpoint order and verifies suffix changes do not alter a sample's earlier student states.
* The last three controls (project, reverse, hybrid_mid) were exploratory additions. Prompt bootstrap intervals are descriptive. Development selection, a weak conversion, short runs and a single data source preclude general claims.

## Paper design

Test whether lag since the last common boundary predicts harmful supervision. Compare exact-only, carry-all, intermediate-only carry and a lag-decayed intermediate loss with fixed total KD weight. Stratify by UTF-8 lag, script and token fertility. Include a shuffled-teacher control, a trained shared projection before unfreezing the student, and a [byte-level baseline](https://arxiv.org/abs/2604.07466). Compare matched-token and matched-time budgets separately. Validate the conversion to convergence first. Freeze hyperparameters on development data and reserve independent multilingual documents and generation tasks for a single final evaluation. Report paired seed differences, document bootstrap intervals, native student NLL, bits per byte on identical lossless text, quality, peak GPU memory and preprocessing costs. Avoid comparing native per-token teacher and student perplexity.
