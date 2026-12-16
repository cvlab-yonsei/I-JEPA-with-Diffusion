# I-JEPA with Diffusion

Self-supervised I-JEPA pretraining on ImageNet-1k that uses diffusion regenerations of real images (LightningDiT) as augmentation.
Representations are evaluated by ImageNet-100 classification.

## Method
- **Regeneration pairs (`d4`)**: each real training image is noised to t\*=0.35 and regenerated without labels (unconditional) by LightningDiT-XL/1 + VA-VAE.
  One side of each JEPA context/target pair is the regeneration, so the encoder learns features that are invariant to the details the generator changes (textures, text, etc.). No extra images and no labels are used.
- **Multiple versions (`d8`, `d19c`)**: the real image and several regenerations each serve as a context for the same targets taken from the real image.
- Every variant is defined in the `VARIANTS` table of `ijepa/train_jepa_v2.py`.

## Layout
| Path | Contents |
|---|---|
| `ijepa/` | Pretraining: `train_jepa_v2.py` (variant trainer), `synth_data.py` (regeneration data loaders), `vit.py`, `models.py` |
| `synth/` | LightningDiT sampling (`ldit.py`), regeneration of real images (`sdedit_real.py`, `sdedit_region.py`) |
| `eval/` | ImageNet-100 evaluation (kNN, linear probe, fine-tuning) |

Checkpoints (`logs/`), evaluation outputs (`results/`) and generated images (`data/`) are not tracked.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
# 1. Regenerate every real training image at t*=0.35 (one process per GPU) -> data/sdedit_ldit
for r in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$r python -m synth.sdedit_real --out data/sdedit_ldit --t-star 0.35 --seed 0 --rank $r --world 4 &
done; wait

# 2. Pretrain a variant (ViT-S/16, 40 epochs)
torchrun --standalone --nproc_per_node=4 ijepa/train_jepa_v2.py --variant d4 --arch vit_small_patch16_224 \
  --epochs 40 --out logs/jepa_v2_d4

# 3. Fine-tune on ImageNet-100: full training set (FT) and the 10% subset
CKPT=logs/jepa_v2_d4/backbone_last.pth
torchrun --standalone --nproc_per_node=4 eval/classify.py --arch vit_small_patch16_224 --mode finetune \
  --ckpt $CKPT --out results/jepa_v2_d4/finetune
torchrun --standalone --nproc_per_node=4 eval/classify.py --arch vit_small_patch16_224 --mode finetune \
  --ckpt $CKPT --out results/jepa_v2_d4/lowdata --train-frac 0.1 --epochs 100
```
`synth/` needs a checkout of the official [LightningDiT](https://github.com/hustvl/LightningDiT) repository and its released weights
(`lightningdit-xl-imagenet256-800ep.pt`, `vavae-imagenet256-f16d32-dinov2.pt`, `latents_stats.pt`).
Point to them with `LDIT_ROOT` and `LDIT_WEIGHTS`; the defaults are the paths on our server.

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

**40-epoch screening** (selected variants)
| Method | FT | 10% |
|---|---|---|
| I-JEPA | 86.08 | 66.50 |
| `v1` | 86.86 | 69.54 |
| `w5` (`v1` + mild isotropic regularization) | 87.12 | 71.00 |
| `d4` | 87.42 | 72.58 |
| `d8` | 88.58 | 74.42 |
| `d19c` (real image + 4 regenerations in one batch) | 88.88 | 76.28 |
| `d20` (`d19c` + InfoNCE across versions) | **89.04** | **76.36** |

## License
This project is released under the [GNU General Public License v3.0](LICENSE).
`synth/` builds on [LightningDiT](https://github.com/hustvl/LightningDiT), which is MIT-licensed.
