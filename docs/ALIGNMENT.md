# A shared offset can expose future text

An initial test compared tokenizer character offsets. It failed when MiniLM emitted a standalone SentencePiece whitespace marker. An offset could include the following character even though the decoded prefix still ended with a space. Gemma had consumed that character. Matching the states leaked text from beyond the student's prefix into its target.

We stopped the first direct attempt and retired its scratch optimizer files. The baseline, overlap and projection runs from that attempt are excluded. The fresh experiment starts again at the original model for every arm. Historical pilot artifacts predate this discovery.

## Invariant

For normalized text x, student state i and teacher state j, the decoded teacher prefix must be a prefix of the decoded student prefix. The student prefix must be a prefix of x. Exact supervision additionally requires equality. A carried state can only come from a preceding shared endpoint. The BOS fallback represents an empty teacher prefix.

1. The original document inclusion filter still uses offset counts so that the source roster stays fixed. Offsets never select teacher states.
2. Reconstruct the byte string emitted at each token. Strip the initial MiniLM metaspace, preserve interior spaces and handle Gemma byte fallback. Exclude partial UTF-8 characters. If the reconstructed string differs from the normalized text, decode prefixes individually.
3. Match nonempty endpoints, skipping trailing-space student states. For the candidate variant use common decoded endpoints and check both re-encoded prefixes and complete continuations.
4. Audit all eligible dev pairs independently with the tokenizer's decode method. The negative control intentionally replaces teacher targets with another document only after within-document alignment.

[Development audit](../evidence/alignment.csv) covers 59,513 eligible positions in 480 documents, including 52,194 exact endpoints. Zero violations were found after correction. This check does not certify arbitrary unseen strings or equivalence of all shared vocabulary pieces.

```bash
python direct/audit.py
```
