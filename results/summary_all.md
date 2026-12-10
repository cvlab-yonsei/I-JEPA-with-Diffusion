# I-JEPA on ImageNet-1k → ImageNet-100 full fine-tuning (val 5,000 imgs, 50-ep fine-tune)

| backbone | params | pretraining | top-1 | top-5 | note |
|---|---|---|---|---|---|
| ViT-B/16 | 85.8M | I-JEPA 100 ep | 90.4 | 97.9 | best 90.6 |
| ViT-B/16 | 85.8M | I-JEPA 60 ep | 89.9 | 97.8 |  |
| ViT-B/16 | 85.8M | I-JEPA 30 ep | 87.3 | 97.1 |  |
| ViT-B/16 | 85.8M | none (random init) | 67.1 | 87.1 | peak lr 5e-4 (stable) |
| ViT-B/16 | 85.8M | none (random init) | 29.5 | 57.5 | peak lr 1e-3 (unstable) |
| ViT-S/16 | 21.7M | I-JEPA 100 ep | 89.2 | 97.4 |  |
| ViT-S/16 | 21.7M | none (random init) | 69.7 | 89.5 | peak lr 5e-4 |
| ViT-S/16 | 21.7M | none (random init) | 68.4 | 88.4 | peak lr 1e-3 |
| ResNet-50 | 23.5M | I-JEPA 100 ep | 86.4 | 97.3 |  |
| ResNet-50 | 23.5M | none (random init) | 84.0 | 95.8 |  |

Fine-tune recipes: ResNet-50 — SGD, lr 0.05@256 (scratch 0.1), wd 5e-5 (scratch 1e-4), label smoothing 0.1, bs 256.
ViT — AdamW, lr 5e-4@256 (→1e-3 @ bs 512), layer decay 0.75 (fine-tune) / 1.0 (scratch), wd 0.05, drop path 0.1, label smoothing 0.1, warmup 5, bs 512.
Augmentation: RandomResizedCrop + horizontal flip only, single center-crop evaluation.

## Pretraining (I-JEPA, IN-1k train, 100 epochs, total batch 2048, 4x RTX PRO 6000)
| backbone | masking | predictor | peak lr | wd | time/epoch | final loss |
|---|---|---|---|---|---|---|
| ResNet-50 | 7x7 cells (32 px), input zeroed | 6L d384 | 1.5e-3 | 0.05 | 3.0 min | 0.189 |
| ViT-B/16 | 14x14 tokens dropped (ctx≈44, tgt≈52) | 12L d384 | 1e-3 | 0.04→0.4 | 3.9 min | 0.186 |
| ViT-S/16 | 14x14 tokens dropped | 6L d384 | 1e-3 | 0.04→0.4 | 2.9 min | 0.158 |

## ResNet-50 frozen-feature protocols (for reference; ViT runs used fine-tuning only per user request)
kNN k=20: 50.0 / 75.8 (random init 9.3 / 23.0); linear probe: 65.4 / 87.5.

Per-backbone details: `results/ijepa_r50/summary.md`, `results/ijepa_vitb/summary.md`, `results/ijepa_vits/summary.md`.
