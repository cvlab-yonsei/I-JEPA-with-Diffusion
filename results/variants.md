# JEPA method variants (vit_small_patch16_224, 40-epoch pretraining on ImageNet-1k)

Both columns are full fine-tuning on ImageNet-100, top-1 (%) on the 5,000-image val set. `Δ` is the change from the baseline variant at the same pretraining budget.

| variant | change | IN-100 full | Δ | IN-100 10% | Δ |
|---|---|---|---|---|---|
| baseline | I-JEPA (baseline): per-image mask sizes, 4 target blocks predicted jointly | 86.1 | – | 66.5 | – |
| v1 | + official-style masking (per-batch block sizes) + each target block predicted independently | 86.9 | +0.8 | 69.5 | +3.0 |
| v2 | v1 + isotropic-Gaussian regularization on the context embedding (LeJEPA-style) | 74.2 | -11.9 | 45.4 | -21.1 |
| v3 | v1 + 4 register tokens + LayerScale | 81.6 | -4.5 | 57.2 | -9.3 |
| v4 | v1 + data2vec-style targets (mean of the last 4 LayerNormed blocks) | 84.9 | -1.2 | 65.4 | -1.1 |
| w1 | v1 + MLP projector: the loss is taken in a projected space, not on the representation itself | 79.8 | -6.2 | 53.8 | -12.7 |
| w2 | v1 + photometrically augmented context view (same crop), so the encoder must be appearance-invariant | 87.0 | +0.9 | 71.0 | +4.5 |
| w3 | v1 + cross-attention predictor: mask tokens query a read-only context | 86.3 | +0.2 | 68.6 | +2.1 |
| w4 | v1 + context levelled to the batch mean instead of truncated to the minimum (~60% more context) | 86.6 | +0.5 | 70.4 | +3.9 |
| w5 | v1 + isotropic-Gaussian regularization at 1/10 the weight that failed in v2 | 87.1 | +1.0 | 71.0 | +4.5 |
| w2g | w2 with the photometric augmentation moved to the GPU (control for the combinations) | 86.6 | +0.5 | 68.6 | +2.1 |
| x1 | v1 + photometric context view + gentle isotropy regularization (w2 + w5) | 86.3 | +0.2 | 67.4 | +0.9 |
| x2 | x1 + context levelled to the batch mean (w2 + w4 + w5) | 86.6 | +0.5 | 68.4 | +1.9 |
| n1 | w5 + distractor tokens: 25% of context tokens come from another image, the encoder must sort them out | 86.1 | +0.0 | 67.0 | +0.5 |
| n2 | w5 + latent rollout: each block re-predicted with the other blocks' predictions as extra context | 86.0 | -0.1 | 69.3 | +2.8 |
| n3 | w5 + saliency-weighted loss: target tokens weighted by how atypical the teacher token is in its image | 87.2 | +1.1 | 69.5 | +3.0 |
| g1 | w5 + GRPO-style weighting, group = image tokens, linear, alpha 0.5 | 86.6 | +0.5 | 69.5 | +3.0 |
| g2 | w5 + GRPO-style weighting, group = image tokens, linear, alpha 1.0 | 87.0 | +0.9 | 69.3 | +2.8 |
| g3 | w5 + GRPO-style weighting, group = the image's 4 target blocks, linear, alpha 1.0 | 86.9 | +0.8 | 69.3 | +2.8 |
| g4 | w5 + GRPO-style weighting, group = image tokens, exponential, alpha 1.0 | 86.6 | +0.5 | 68.7 | +2.2 |
| s1 | w5 + stochastic predictor: 4 hypotheses per block from sampled latent codes, relaxed WTA + GRPO on the code sampler | 86.0 | -0.1 | 67.1 | +0.6 |
| s2 | s1 without the GRPO term (multi-hypothesis relaxed WTA only, sampler fixed at N(0, I)) | 85.5 | -0.6 | 66.6 | +0.1 |
| s1_w5 | w5 re-run with pretraining seed 1 (noise control: same recipe, different seed) | 86.4 | +0.4 | 68.6 | +2.1 |
| d1 | w5 + LightningDiT synthetic images: half of every epoch drawn from the generated pool (same steps) | 86.5 | +0.4 | 68.8 | +2.3 |
| d2 | d1 with sibling targets: context from one generated sample, targets from its re-noised sibling (same crop) | 86.6 | +0.5 | 72.0 | +5.5 |
| d4 | real images only; half served as (real, unconditional LightningDiT SDEdit regeneration t*=0.35) context/target pairs | 87.4 | +1.3 | 72.6 | +6.1 |
| d5 | d4 with a stronger perturbation (t*=0.25) | 87.4 | +1.3 | 72.6 | +6.1 |
| d6 | d4 with a weaker perturbation (t*=0.5) | 87.7 | +1.6 | 71.7 | +5.2 |
| d7 | d4 with a curriculum: perturbation grows t*=0.5 -> 0.35 -> 0.25 over pretraining | 87.5 | +1.4 | 72.4 | +5.9 |
| d8 | real images only; every image with all 3 regenerations (t*=0.5/0.35/0.25) as 4 contexts for the same real-image targets | 88.6 | +2.5 | 74.4 | +7.9 |
| d9 | d4 + block-level InfoNCE: each predicted block vs. the other images' target blocks (negatives), weight 0.05 | 86.7 | +0.7 | 71.2 | +4.7 |
| d10 | d4 with only the target blocks regenerated (t*=0.35 inpainting); fixed per-image crop + 4 6x6 target blocks, context real, targets from the regeneration | 85.9 | -0.1 | 69.2 | +2.7 |
| d10c | control for d10: same fixed crops / blocks / direction, whole-image regeneration (d4's pool) | 87.1 | +1.1 | 71.6 | +5.1 |
| d11 | inverse of d10: target blocks kept, everything else regenerated (t*=0.35); context from the regeneration, targets real | 86.8 | +0.7 | 69.3 | +2.8 |
| d11c | control for d11: same fixed crops / blocks / direction (context regenerated, targets real), whole-image regeneration | 86.8 | +0.8 | 69.8 | +3.3 |
| d12 | d11's regenerations (target blocks kept, rest regenerated) with d4's random direction per pair | 87.4 | +1.3 | 70.8 | +4.3 |
| d12c | control for d12: same fixed crops / blocks, random direction, whole-image regeneration | 87.2 | +1.1 | 71.4 | +4.9 |
| d13 | d10's target-only regenerations with random direction (grid cell: target-only x random) | 86.1 | +0.0 | 69.0 | +2.5 |
| d14 | d11's target-kept regenerations with context real, targets from the regeneration (grid cell: target-kept x context real) | 86.3 | +0.2 | 71.5 | +5.0 |
| d15 | d10's target-only regenerations with context from the regeneration, targets real (grid cell: target-only x context regenerated) | 86.4 | +0.3 | 67.6 | +1.1 |
| d16_k2 | d4 with 2 regenerations per image (t*=0.35, noise seeds 0-1), one drawn at random per pair | 87.7 | +1.6 | 73.0 | +6.5 |
| d16_k4 | d4 with 4 regenerations per image (t*=0.35, noise seeds 0-3), one drawn at random per pair | 87.3 | +1.2 | 72.8 | +6.3 |
| d19 | d8-style batch with 4 regenerations per image (t*=0.35, seeds 0-3), N*(1+4) images, + InfoNCE over all of them (positives = same source image, global batch), weight 0.05 | 43.1 | -42.9 | 18.2 | -48.3 |
| d19c | control for d19: same multi-version batch and JEPA loss, no InfoNCE | 88.9 | +2.8 | 76.3 | +9.8 |
| d20 | d19 with the InfoNCE on its own views: independent crop, flip and colour jitter per version, half the tokens, MLP head (256); JEPA passes unchanged. Control = d19c | 89.0 | +3.0 | 76.4 | +9.9 |
