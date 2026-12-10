# Improved JEPA recipe vs. the original I-JEPA implementation

100-epoch pretraining on ImageNet-1k, identical fine-tuning recipes. ImageNet-100 val top-1 (%), 5,000 images. `10%` is the low-data protocol (12.7k training images, 100-epoch fine-tune).

| backbone | I-JEPA | improved | Δ | I-JEPA 10% | improved 10% | Δ |
|---|---|---|---|---|---|---|
| ViT-S/16 | 89.2 | 90.1 | +0.9 | 75.8 | 78.1 | +2.3 |
| ViT-B/16 | 90.4 | 90.7 | +0.3 | 81.3 | 81.8 | +0.6 |

### Adding SDEdit pairs (d4, ViT-S/16, 100 epochs, 2026-11-23)

`d4` = `v1` + isotropic-Gaussian regularization at weight 0.01 (`w5`) + half of the samples served as (real image,
unconditional LightningDiT SDEdit regeneration at t*=0.35) context/target pairs. Same fine-tuning protocols.

| backbone | I-JEPA | improved (v1) | d4 | d4 vs v1 | I-JEPA 10% | v1 10% | d4 10% | d4 vs v1 |
|---|---|---|---|---|---|---|---|---|
| ViT-S/16 | 89.2 | 90.1 | 90.4 | +0.3 | 75.8 | 78.1 | 79.7 | +1.6 |

`d6` (same as `d4` but t*=0.5, stronger regeneration; 100 epochs, resumed at epoch 62 after an interruption): ViT-S/16 FT 90.0, 10% 79.2 (vs d4 90.4 / 79.7).

`d8` (multi-version contexts: the real image and its three regenerations at t*=0.5/0.35/0.25 each predict the real image's targets; 100 epochs): ViT-S/16 FT 90.6, 10% 79.1 (vs d4 90.4 / 79.7).

At the 20-epoch checkpoint of the same 100-epoch runs (`backbone_ep019.pth`, FT 50 ep, 2026-12-03): I-JEPA 83.8 (`results/ijepa_vits/finetune_ep019`) vs d4 84.8 (`results/final_d4_vits/finetune_ep019`), +1.0; at 100 epochs 89.2 vs 90.4, +1.2. Most of the 83.8 -> 90.4 gap is pretraining length, not the method.

### Pretraining data: IN-1k vs IN-100 only (I-JEPA ViT-S/16, 2026-12-02)

Same I-JEPA recipe and evaluation; the IN-100-only runs pretrain on the 126,689 training images of the 100 evaluation classes.

| pretraining data | epochs | steps | IN-100 FT | IN-100 10% |
|---|---|---|---|---|
| none (random init) | - | 0 | 69.7 | 33.5 |
| IN-100 only | 100 | 6,100 | 75.4 | 47.4 |
| IN-100 only | 1025 | 62,525 | 87.2 | 72.1 |
| IN-1k | 100 | 62,500 | 89.2 | 75.8 |

## What the improvement is

`v1` fixes two deviations of the original implementation from I-JEPA as published, nothing else:

1. **Mask block sizes are drawn once per batch** (positions still per image). With per-image sizes, truncating the
   context to the per-batch minimum threw away most of it: 44 of 196 tokens survived, against 52 with the fix.
2. **Each of the four target blocks is predicted on its own.** Putting all four in one predictor sequence let them
   attend to one another, so a block could be reconstructed from its neighbours instead of from the context.

## What did not work (ViT-S/16, 40-epoch screening, see results/variants.md)

| direction | IN-100 full | vs. v1 |
|---|---|---|
| isotropic-Gaussian regularization (LeJEPA-style), weight 0.1 | 74.2 | -12.7 |
| register tokens + LayerScale 1e-4 | 81.6 | -5.3 |
| data2vec-style multi-layer targets | 84.9 | -2.0 |

The regularizer saturated at its floor by epoch 8, i.e. the constraint was binding for 80% of training; a weight one
or two orders of magnitude smaller is the obvious retry. LayerScale at 1e-4 starts the residual branches near zero,
which a 40-epoch budget never recovers from. The multi-layer target is within ~2 points and may simply need a
teacher that is further along.

## Caveats

Single seed per configuration. The ViT-S gain (+0.9 full, +2.3 low-data) is larger than the ViT-B gain (+0.3, +0.6);
for ViT-B the original run's best fine-tuning epoch reached 91.1 against the improved run's 90.9, so at this budget
the ViT-B difference is not outside run-to-run noise. The screening ranking was established at a 40-epoch budget and
only v1 was re-run at 100 epochs.
