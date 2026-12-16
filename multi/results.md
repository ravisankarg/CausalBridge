# Multilingual next-token prediction on MASSIVE 1.1

Each language has 256 held-out utterances. Accuracy excludes the first token. NLL uses the same positions. Macro gives each language equal weight. Differences are percentage points against continued CE. Intervals are paired 95% bootstrap intervals over source IDs, conditional on the three seeds.

| Method | en-US | es-ES | hi-IN | ta-IN | ar-SA | ja-JP | Macro % | Δ pp | 95% interval | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 15.17 | 14.31 | 11.76 | 7.76 | 5.69 | 10.99 | 10.946 | -0.836 | [-1.109, -0.570] | 8.4371 |
| ce | 15.50 | 14.96 | 13.03 | 8.97 | 6.71 | 11.52 | 11.782 | +0.000 | [+0.000, +0.000] | 8.1442 |
| reverse | 15.88 | 15.24 | 13.27 | 8.90 | 6.48 | 11.36 | 11.854 | +0.072 | [-0.038, +0.183] | 8.1310 |
| lexical | 16.13 | 14.96 | 13.00 | 8.85 | 6.48 | 11.25 | 11.778 | -0.004 | [-0.135, +0.127] | 8.1369 |
| project | 16.10 | 15.06 | 13.27 | 9.06 | 6.62 | 11.59 | 11.948 | +0.166 | [+0.058, +0.276] | 8.1361 |
| candidate | 15.70 | 15.09 | 13.10 | 9.14 | 6.66 | 11.64 | 11.886 | +0.104 | [+0.019, +0.187] | 8.1501 |
| shared | 15.68 | 14.76 | 12.46 | 8.72 | 6.43 | 11.28 | 11.554 | -0.227 | [-0.332, -0.125] | 8.1655 |
| dual | 15.52 | 14.87 | 12.86 | 8.59 | 6.32 | 11.20 | 11.560 | -0.221 | [-0.354, -0.091] | 8.1627 |
| dual_mid | 15.72 | 14.77 | 12.73 | 8.65 | 5.99 | 11.18 | 11.506 | -0.275 | [-0.412, -0.139] | 8.1644 |
| carry_dual | 15.81 | 14.99 | 12.83 | 8.54 | 6.52 | 11.25 | 11.656 | -0.126 | [-0.249, -0.008] | 8.1617 |
| carry_dual_mid | 15.82 | 14.87 | 12.73 | 8.48 | 6.16 | 11.12 | 11.532 | -0.249 | [-0.388, -0.113] | 8.1711 |
| hybrid_mid | 15.61 | 14.82 | 12.83 | 8.63 | 6.01 | 11.23 | 11.522 | -0.260 | [-0.395, -0.126] | 8.1659 |
| overlap | 16.10 | 14.91 | 13.13 | 8.87 | 6.53 | 11.33 | 11.811 | +0.029 | [-0.087, +0.146] | 8.1332 |
| hidden | 15.84 | 14.92 | 12.76 | 8.97 | 6.53 | 11.36 | 11.733 | -0.049 | [-0.127, +0.031] | 8.1479 |

## Paired contrasts

| A minus B | Seed 17 | Seed 29 | Seed 43 | Mean pp | 95% interval |
|---|---:|---:|---:|---:|---:|
| baseline minus ce | -1.014 | -0.852 | -0.641 | -0.836 | [-1.109, -0.570] |
| reverse minus ce | +0.083 | +0.022 | +0.111 | +0.072 | [-0.038, +0.183] |
| lexical minus ce | -0.193 | +0.059 | +0.123 | -0.004 | [-0.135, +0.127] |
| project minus ce | +0.064 | +0.174 | +0.261 | +0.166 | [+0.058, +0.276] |
| candidate minus ce | +0.039 | +0.103 | +0.169 | +0.104 | [+0.019, +0.187] |
| shared minus ce | -0.336 | -0.244 | -0.102 | -0.227 | [-0.332, -0.125] |
| dual minus ce | -0.310 | -0.191 | -0.163 | -0.221 | [-0.354, -0.091] |
| dual_mid minus ce | -0.411 | -0.293 | -0.123 | -0.275 | [-0.412, -0.139] |
| carry_dual minus ce | -0.346 | -0.120 | +0.087 | -0.126 | [-0.249, -0.008] |
| carry_dual_mid minus ce | -0.525 | -0.247 | +0.023 | -0.249 | [-0.388, -0.113] |
| hybrid_mid minus ce | -0.394 | -0.252 | -0.134 | -0.260 | [-0.395, -0.126] |
| overlap minus ce | -0.077 | +0.050 | +0.115 | +0.029 | [-0.087, +0.146] |
| hidden minus ce | -0.055 | -0.050 | -0.042 | -0.049 | [-0.127, +0.031] |
| dual minus reverse | -0.393 | -0.214 | -0.274 | -0.294 | [-0.393, -0.195] |
| dual_mid minus dual | -0.101 | -0.102 | +0.040 | -0.054 | [-0.137, +0.029] |
| carry_dual_mid minus carry_dual | -0.179 | -0.127 | -0.064 | -0.123 | [-0.207, -0.041] |
| carry_dual_mid minus dual_mid | -0.114 | +0.046 | +0.146 | +0.026 | [-0.050, +0.106] |
| hybrid_mid minus dual_mid | +0.017 | +0.041 | -0.011 | +0.016 | [-0.041, +0.070] |

1536 utterances from 1230 source IDs, 12038 scored positions. Intervals use 5,000 bootstrap draws and are unadjusted for multiple comparisons. The seed columns show run-to-run variability separately.

## Training cost and coverage

| Arm | Mean seconds | Peak allocated MB | Coverage |
|---|---:|---:|---:|
| ce | 8.4 | 2079 | — |
| reverse | 14.3 | 2465 | — |
| lexical | 13.7 | 2479 | 0.642 |
| project | 19.0 | 2493 | 0.899 |
| candidate | 19.7 | 2053 | 1.000 |
| shared | 14.4 | 1995 | — |
| dual | 16.7 | 2317 | — |
| dual_mid | 17.0 | 2333 | — |
| carry_dual | 17.0 | 2514 | — |
| carry_dual_mid | 16.6 | 2504 | — |
| hybrid_mid | 17.4 | 2147 | — |
| overlap | 14.1 | 2110 | 0.870 |
| hidden | 13.1 | 1902 | — |

Timing includes a midpoint checkpoint and excludes preparation, warm-up, projection fitting and evaluation. Coverage is retained probability within teacher top 8,192 for project, absolute retained teacher mass for lexical, total shared mass for overlap and fraction of examples with four candidates for candidate.
