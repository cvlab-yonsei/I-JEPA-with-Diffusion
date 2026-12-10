# GRPO-style loss weighting: seed-controlled comparison (ViT-S/16, 40-epoch pretraining)

ImageNet-100 val top-1 (%). Full data: one fine-tune. 10% data: fine-tune seeds 0, 1, 2 on the same backbone (same 10% subset), mean ± sample std.

| variant | what | full data | 10% data | 10% runs |
|---|---|---|---|---|
| w5 | reference: v1 + gentle isotropy regularization | 87.1 | 70.8 ± 0.2 | 3: 71.0 / 70.7 / 70.7 |
| w5 (pretrain seed 1) | same recipe, different pretraining seed | 86.4 | 68.5 ± 0.1 | 3: 68.6 / 68.5 / 68.4 |
| g1 | token group, linear, alpha 0.5 | 86.6 | 69.8 ± 0.4 | 3: 69.5 / 70.3 / 69.7 |
| g2 | token group, linear, alpha 1.0 | 87.0 | 69.2 ± 0.1 | 3: 69.3 / 69.2 / 69.0 |
| g3 | 4-block group, linear, alpha 1.0 | 86.9 | 69.4 ± 0.2 | 3: 69.3 / 69.3 / 69.6 |
| g4 | token group, exponential, alpha 1.0 | 86.6 | 69.0 ± 0.5 | 3: 68.7 / 69.6 / 68.7 |

Reading: the two pretraining seeds of w5 differ by 2.4 points on the 10% protocol, far more than fine-tune seeds do (std <= 0.5). Pretraining-seed noise dominates, so a single pretraining run per variant cannot resolve differences of 1-2 points; the g1-g4 means all fall inside the w5 range.
