# Representation and boundary diagnostics

The shared vocabulary has 101,316 literal strings and 101,311 after special-token exclusion. Its mean teacher mass is 86.98% on sampled exact training boundaries, averaged over three seeds. Test coverage below is a separate count over eligible character endpoints.

| Locale | Shared boundary % | Shared training mass % | Aligned span examples |
|---|---:|---:|---:|
| en-US | 88.96 | 84.05 | 256 |
| es-ES | 83.89 | 88.38 | 256 |
| hi-IN | 85.03 | 89.90 | 256 |
| ta-IN | 76.36 | 82.72 | 256 |
| ar-SA | 80.35 | 89.44 | 256 |
| ja-JP | 82.17 | 87.42 | 136 |

## Seed 17 only

Percentages are language macro averages. Exact and unmatched columns concern student next-token accuracy at shared and unshared boundaries. The final two columns come from supervised linear probes on frozen decoder features. F1 requires exact boundaries and ignores slot type. Models were replayed from saved weights and checked against the complete original test records.

| Arm | Exact | Unmatched | Slot F1 | Intent accuracy |
|---|---:|---:|---:|---:|
| baseline | 10.67 | 12.29 | 25.76 | 17.90 |
| ce | 11.68 | 12.99 | 28.75 | 18.10 |
| reverse | 11.90 | 12.39 | 28.43 | 17.58 |
| carry_dual_mid | 11.30 | 11.70 | 25.06 | 16.34 |
| lexical | 11.52 | 12.58 | 28.22 | 17.64 |
| project | 11.78 | 12.83 | 28.80 | 17.90 |
| candidate | 11.74 | 12.84 | 29.26 | 17.84 |
| shared | 11.37 | 12.47 | 26.17 | 15.62 |
| dual | 11.56 | 11.82 | 26.32 | 15.43 |
| dual_mid | 11.43 | 11.86 | 25.09 | 16.28 |
| carry_dual | 11.45 | 12.09 | 25.98 | 15.82 |
| hybrid_mid | 11.47 | 11.75 | 24.96 | 16.02 |
| overlap | 11.64 | 12.69 | 28.68 | 17.71 |
| hidden | 11.62 | 12.87 | 27.97 | 17.58 |

Gemma with the fitted student-space readout scores 14.93% on shared endpoints. This uses teacher features at inference and is not a deployed student score.

These probes are exploratory. No seed-averaged entity or intent ranking can be inferred from them. The MASSIVE slot annotation task differs from general named entity recognition.
