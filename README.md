# I-JEPA with Diffusion

Self-supervised I-JEPA pretraining on ImageNet-1k that uses diffusion regenerations of real images (LightningDiT) as augmentation.
Representations are evaluated by ImageNet-100 classification.

## Method
- **Regeneration pairs (`d4`)**: each real training image is noised to t\*=0.35 and regenerated without labels (unconditional) by LightningDiT-XL/1 + VA-VAE.
  One side of each JEPA context/target pair is the regeneration, so the encoder learns features that are invariant to the details the generator changes (textures, text, etc.). No extra images and no labels are used.
- **Multiple versions (`d8`, `d19c`)**: the real image and several regenerations each serve as a context for the same targets taken from the real image.
- Descriptions and results of all variants are in `results/variants.md`.

## Layout
| Path | Contents |
|---|---|
| `ijepa/` | Pretraining: `train_jepa_v2.py` (variant trainer), `synth_data.py` (regeneration data loaders), `vit.py`, `models.py` |
| `synth/` | LightningDiT sampling (`ldit.py`), regeneration of real images (`sdedit_real.py`, `sdedit_region.py`) |
| `eval/` | ImageNet-100 evaluation (kNN, linear probe, fine-tuning) |
| `scripts/` | Run, sweep and aggregation scripts |
| `results/` | Per-run `result.json` and evaluation logs, summary tables |
| `logs/` | Pretraining logs (checkpoints and generated data are not in the repository) |
| `docs/` | Presentation slides, research journal |

## Usage
```bash
# 1. Regenerate the real training images (t*=0.35), then pretrain and evaluate d4
setsid nohup scripts/sdedit_chain.sh >> logs/sdedit_chain.log 2>&1 < /dev/null &

# 2. Variant screening: ViT-S/16, 40-epoch pretraining -> ImageNet-100 fine-tuning (full and 10%)
VARIANTS="d4 d8" setsid nohup scripts/sweep_variants.sh >> logs/sweep_variants.log 2>&1 &

# 3. 100-epoch pretraining + evaluation
VARIANT=d4 ARCHS="vits:vit_small_patch16_224" setsid nohup scripts/final_variant.sh > logs/final_variant.log 2>&1 &
```
LightningDiT code comes from the official repository, and its weights are read from `/dataset/pretrained_weight/LightningDiT/`.

## Evaluation
- Top-1 accuracy on the ImageNet-100 val set (5,000 images).
- **FT**: 50-epoch fine-tuning on the full ImageNet-100 training set.
- **10%**: 100-epoch fine-tuning on a class-stratified 10% subset (about 12.7k images).
- Each configuration is a single run with one seed.

## Results (ViT-S/16)
**100-epoch pretraining**
| Method | FT | 10% |
|---|---|---|
| I-JEPA | 89.18 | 75.82 |
| Improved recipe (`v1`) | 90.10 | 78.08 |
| + regeneration pairs, t\*=0.35 (`d4`) | 90.38 | **79.72** |
| + regeneration pairs, t\*=0.5 (`d6`) | 90.02 | 79.20 |
| Multi-version contexts (`d8`) | **90.56** | 79.14 |

**40-epoch screening** (full list in `results/variants.md`)
| Method | FT | 10% |
|---|---|---|
| I-JEPA | 86.08 | 66.50 |
| `v1` | 86.86 | 69.54 |
| `w5` (`v1` + mild isotropic regularization) | 87.12 | 71.00 |
| `d4` | 87.42 | 72.58 |
| `d8` | 88.58 | 74.42 |
| `d19c` (real image + 4 regenerations in one batch) | 88.88 | 76.28 |
| `d20` (`d19c` + InfoNCE across versions) | **89.04** | **76.36** |

Results for other backbones (ViT-B/16, ResNet-50) are in `results/summary_all.md` and `results/final_comparison.md`.
