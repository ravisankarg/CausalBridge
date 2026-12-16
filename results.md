# Local development pilot

| Arm | Dev NLL | Difference vs CE | 95% prompt interval | Top 1 | Seconds |
|---|---:|---:|---:|---:|---:|
| ce | 11.07501 | +0.00000 | [+0.00000, +0.00000] | 6.44% | 1.82 |
| lexical | 11.07215 | -0.00286 | [-0.00442, -0.00131] | 6.05% | 3.25 |
| shared | 11.09333 | +0.01832 | [+0.01342, +0.02325] | 6.26% | 3.56 |
| candidate | 11.09527 | +0.02026 | [+0.01703, +0.02351] | 6.35% | 3.81 |
| dual | 11.08754 | +0.01253 | [+0.00813, +0.01703] | 6.01% | 4.21 |
| dual_mid | 11.08973 | +0.01471 | [+0.00996, +0.01949] | 5.98% | 4.24 |
| carry_dual | 11.08928 | +0.01427 | [+0.00953, +0.01918] | 5.94% | 4.28 |
| carry_dual_mid | 11.09300 | +0.01798 | [+0.01260, +0.02361] | 5.91% | 4.32 |
| project | 11.07461 | -0.00040 | [-0.00206, +0.00114] | 6.24% | 6.23 |
| reverse | 11.07094 | -0.00407 | [-0.00511, -0.00303] | 6.30% | 3.67 |
| hybrid_mid | 11.09009 | +0.01508 | [+0.01030, +0.01991] | 5.96% | 4.32 |

Nats per student token, lower is better. Paired bootstrap over 64 prompts after averaging the three fixed seeds. Intervals exclude seed uncertainty and are unadjusted for multiple comparisons. Seconds cover 64 training updates only, excluding conversion, readout calibration, mapping and evaluation.
