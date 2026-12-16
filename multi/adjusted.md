# Additional paired accuracy checks

Bonferroni percentile intervals for twelve KD comparisons with CE, nominal 95% family coverage. Resampled 50,000 sets of source IDs on CUDA, conditional on the observed seeds. This post-hoc check does not resolve training-seed uncertainty.

| Method | Lower pp | Upper pp |
|---|---:|---:|
| reverse | -0.0882 | +0.2400 |
| lexical | -0.1923 | +0.1883 |
| project | +0.0120 | +0.3253 |
| candidate | -0.0226 | +0.2305 |
| shared | -0.3787 | -0.0787 |
| dual | -0.4175 | -0.0278 |
| dual_mid | -0.4734 | -0.0824 |
| carry_dual | -0.3049 | +0.0519 |
| carry_dual_mid | -0.4485 | -0.0475 |
| hybrid_mid | -0.4561 | -0.0671 |
| overlap | -0.1350 | +0.1974 |
| hidden | -0.1627 | +0.0696 |

Exploratory pairwise accuracy differences with standalone 95% intervals

* project minus overlap  +0.137 pp [+0.082, +0.195]
* project minus reverse  +0.094 pp [-0.030, +0.216]
* project minus candidate  +0.063 pp [-0.063, +0.188]
