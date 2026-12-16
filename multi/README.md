# Where does cross-tokenizer supervision help?

> Historical pilot. See the [alignment audit](../docs/ALIGNMENT.md) before interpreting these numbers. The corrected study starts at the original encoder.

Gemma 3 270M base to causal mMiniLMv2 on six MASSIVE 1.1 locales, fixed student-update budget. All 39 runs completed locally. The [protocol](PROTOCOL.md) describes the rebuilt decoder, eligibility rules and adaptations of published methods. See [full accuracy and loss tables](results.md), [multiplicity check](adjusted.md), [frozen-feature probes](diagnostics.md) and [per-language seed metrics](metrics.csv).

![Accuracy differences by method](accuracy.svg)

## Findings for a paper

Continued CE improved macro accuracy from 10.946% to 11.782%. The X-Token variant improved this by 0.166 percentage points to 11.948%, with positive differences for three seeds and five of six languages. The adjusted source-bootstrap interval was +0.012 to +0.325 points. Arabic was the exception. The additional gain from distillation was about one fifth the size of the gain from continued CE. Its update time was about 2.3 times CE. A matched-time CE comparison remains open.

The best average NLL came from the teacher-to-student projection (8.1310 vs 8.1442 CE). The X-Token variant beat exact vocabulary overlap by 0.137 points in accuracy, but the intervals for its differences from reverse and candidate included zero. The exact shared vocabulary captured 86.98% of teacher mass yet its accuracy difference from CE was just +0.029 points. The supplied cloud study's 101,311 common non-special token strings were reproduced. Different training regimes and language samples preclude pooling outcomes.

The combined carry, dual-space and intermediate recipe reached 11.532%. Adding the upward KL to reverse reduced accuracy by 0.294 points on average. Adding intermediate matching to carry_dual reduced it by 0.123 points. Carry itself had a small and uncertain effect when comparing the two dual-plus-intermediate arms. These contrasts motivate calibrating the upward bridge and matching total auxiliary weight before attributing the loss to alignment.

The candidate variant had the highest single-seed untyped slot F1 (29.26% vs 28.75% CE). Continued CE had the highest intent accuracy (18.10%). The hidden-only arm did not reproduce the cloud study's entity ranking in this different probe. Only 136 of 256 Japanese examples met exact span alignment requirements, versus all 256 in each other language. This selection limits interpretation.

## Claim boundary

These results support a small fixed-budget accuracy improvement over continued CE for a sparse vocabulary projection on this sample. They cannot establish superiority over the other leading methods, convergence, general multilingual generation or RAG performance. A follow-up should use fresh test data, multiple independently warmed initializations, matched time and loss weights, and span scoring robust to subword splits. The current test set has been reported and should not guide tuning for a confirmatory claim.
