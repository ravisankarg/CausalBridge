# Is this a paper?

**Planning assessment, 17 December 2026** — The useful question is how much multilingual generation quality a separate decoder can deliver for a fixed additional weight and runtime budget when a large vocabulary table is already present. The retrieval encoder is an unchanged dependency. Evaluate only the new decoder and the shared storage contract.

## What would make this useful?

1. Verify that the target runtime actually shares the frozen table. State incremental bytes relative to the installed encoder and total bytes for deployment without it. Measure memory, time to first token and sustained decoding speed across context lengths.
2. Compare with a standalone decoder that fits the same incremental budget. Use the same generation tasks and count the standalone decoder's vocabulary costs. A private trainable vocabulary plus the same body provides a separate quality reference.
3. Test LoRA and KD independently using the [four-way comparison](../CHARTER.md). Both CE and KD decoders can reuse the table. Any memory savings from sharing alone are independent of the teacher. Measure whether KD improves multilingual generation relative to tuned CE after accounting for teacher compute.
4. Confirm any finding on another table or teacher before claiming generality. The strongest practical outcome would be a quality advantage at equal incremental bytes and acceptable latency. Merely combining known techniques is insufficient.

## What the existing evidence can support

The [single-seed development run](../evidence/STOP.md) used pretrained encoder blocks and no embedding LoRA. It provides diagnostic ideas only. The cold reference already had one correct prediction out of 60,960. Some variants might simply never have learned useful context. A constant winning token can coexist with context-sensitive changes to other logits. Check prediction diversity **and** the benefit of a true prefix compared with shuffled contexts.

At 10,000,640 targets, the shared teacher head gained 0.48 percentage points over CE and consumed 1.76 times as many update seconds. Dual-space gained 0.39 points at 2.25 times the cost. In the [logged curves](../evidence/curve.csv), CE reached 23.92% after 3,106 seconds while dual-space reached 21.63% after 3,481 seconds at 5,000,960 targets. These are observations at different checkpoints. They motivate a controlled fixed-time comparison. They do not establish an efficiency win.

## What others have already shown

| Prior work | Implication |
|---|---|
| [Wang et al., ICML 2022, Fig. 6](https://proceedings.mlr.press/v162/wang22u/wang22u.pdf) | Adapting a bidirectional masked model to causal prediction by changing the attention mask and continuing training has precedent. |
| [ACL 2025 pretraining distillation study](https://aclanthology.org/2025.acl-long.181.pdf) | Changing distillation weight during training has been explored. Teacher timing remains a secondary comparison in the fresh decoder. |
| [DSKD, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1010/) and [DWA-KD, Findings of EACL 2026](https://aclanthology.org/2026.findings-eacl.181/) | Projecting between prediction spaces, aligning tokens and weighting dual-space transfer have precedent. Combining these components alone is a weak contribution. |
| [Distillation Traps and Guards, ACL 2026](https://aclanthology.org/2026.acl-long.908/) and [Below the Noise Floor, preprint](https://arxiv.org/abs/2608.27729) | Prior studies examine instability and seed-dependent KD failures. The latter concerns function routing. It does not explain this next-token behavior. |
| [Gains and Collapse in On-Policy Distillation, preprint](https://arxiv.org/abs/2610.03185) | Repetitive generated responses during on-policy training differ from constant teacher-forced predictions on diverse source texts. Track these separately. |
| [Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock, preprint](https://arxiv.org/abs/2611.39489) | Small students, byte alignment and low teacher memory are already studied. A laptop implementation by itself is insufficient. |
| [KD vs. pretraining under fixed compute](https://arxiv.org/abs/2404.19319) | Teacher cost can change the comparison. This study uses masked LM training. We need a direct causal conversion measurement. |

## When to revise the claim

A failure of physical sharing limits claims about runtime memory. A full-vocabulary projection may still dominate token latency. If the adapter accounts for the entire gain, report that finding and avoid attributing it to KD. If a tuned standalone model matches generation quality and costs less, reassess the use case. If the fresh decoder shows prediction collapse, first test implementation parity, training stability and seed sensitivity before proposing a mechanism.

The archived measurements cannot predict the new architecture's runtime or training needs. Use the [matched learning curves](EXPERIMENTS.md) to estimate how much further training is needed.
