# Inputs and provenance

## Model cache

Use standard Hugging Face cache snapshots below `~/.cache/huggingface/hub`. The loader verifies the weights against their content-addressed blob names. Preserve snapshot symlinks. Download only from authorized upstream repositories, after accepting the applicable Gemma terms. Do not commit credentials, model binaries or tokenizer assets.

| Source | Revision | Required files |
|---|---|---|
| nreimers/mMiniLMv2-L12-H384-distilled-from-XLMR-Large | d828558d1a570cbbb5e62a8dbf85c8f18bf7982a | config.json and tokenizer.json |
| Same student, converted serialization | 7bb5245b14376eb5297d03d213f176ca0c4a6b04 | model.safetensors |
| google/gemma-3-270m | 9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1 | config.json, tokenizer.json and model.safetensors |

The new decoder uses the original vocabulary, tokenizer and frozen word matrix only. Verify the exact row order and table digest against the deployed retrieval instance before claiming sharing. Initialize new causal blocks and decoder-only LoRA. Tie the decoder lookup and output to the same effective matrix. The archived direct study also loaded the pretrained encoder blocks and masked LM transform and bias. Those weights are excluded from the new decoder. The teacher is the frozen base model.

## Text source

Only `../CGQP/data/corpus-v4/prepared/train.jsonl` is read. It is an existing local preprocessed multilingual corpus with external provenance and filtering. The selected sources include FineWiki, FineWeb2 and mC4. Source proportions vary by language, so between-language differences are confounded by domain. The source is 38,752,736,027 bytes with SHA-256 `cec2d00e8d728ac3f0b3e90b74653f3825d91f341441019891a39644fff2be8f`. A generic public download of the original components will not recreate its byte offsets. The original manifest resides beside that training file on the laptop. Respect the source datasets' licenses and preserve the upstream evaluation exclusions.

- The new train, development and test partitions are all drawn from that **training file only**. Never read the parent project's evaluation data to recreate this experiment.
- The index retains at most one record per source group. It shuffles by language and stores byte offsets. NFKC-normalize the first 1,500 characters, collapse whitespace and limit to 1,100 characters. Take a 128-token student prefix, then re-encode to verify length. Both tokenizers must reproduce the normalized excerpt exactly. Drop unknown or special IDs, excessive teacher length and insufficient preliminary endpoint counts.
- Deduplicate normalized excerpts globally using a 128-bit SHA-256 prefix. Store document references and hashes locally. The first 48 retained records per language are development, the next 1,024 are held out and the following 39,063 are training. Balanced incremental tranches are shuffled per seed. Exact deduplication cannot rule out translations, near-duplicates or model pretraining exposure.
- `direct/offsets.json`, split indexes and per-document metrics stay untracked. No original article text belongs in Git. The [input digests](../evidence/inputs.sha256) identify the frozen index versions. Use a separate directory and a distinct protocol for a new source.

## Supervised diagnostics for the archived direct study

Use the original MASSIVE 1.1 archive at `~/.cache/cgqp-benchmarks/amazon-massive-dataset-1.1.tar.gz`. Its SHA-256 is `4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577`. See [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) and the archive citation and license.

Each of ten locales contributes 1,024 train, 64 dev and 256 test utterances from their respective official partitions, restricted to lossless, nonempty examples of at most 32 tokens. Prior pilot test source IDs and token sequences are excluded by hashes in `direct/previous.sha256`. These hashes allow filtering without distributing prior utterances. Duplicates are removed across languages. Exclude unrepresentable exact spans from the typed BIO task only. Intent examples remain eligible. Fit eight epochs of linear probes with training-only standardization, batch size 512, AdamW 0.003 and seed 121. Report the number of examples scored for each locale.

## Portability boundary

A new machine needs the exact authorized inputs and a compatible local GPU for numerical replication. Git does not include the external CGQP corpus builder, datasets, venv, trained weights or optimizer states. The historical pilots additionally depend on the earlier local Open PerfectBlend shard. Do not substitute those scripts for the primary workflow.

## Training roster check

Run `python direct/roster.py` locally to re-tokenize each selected training excerpt from its offset, check its hash and language, and report the minimum usable exact positions in each language and tranche. This reads the entire selected training roster. It performs no model inference. The [initial verification](../evidence/roster.csv) found 42,407,288 exact positions out of 48,459,664 eligible positions across 390,630 training documents. The minimum was 65 exact positions in a document. Every document supported sampling 32 positions without replacement. This verifies input reconstruction and selection counts. Only the independent dev audit compares every selected endpoint to native prefix decoding.
