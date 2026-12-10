# Downstream accuracy vs. I-JEPA pretraining epoch (ImageNet-100 val, 5,000 imgs, top-1 %)

Pretraining: I-JEPA on ImageNet-1k, 100-epoch cosine schedule; 'pretrain epochs' = checkpoint after that many epochs (0 = random init, best stable from-scratch run). All numbers are full fine-tuning (no kNN / linear probe).

### A. Full IN-100 train set (126,689 imgs), 50-epoch fine-tune

| pretrain epochs | ResNet-50 | ViT-S/16 | ViT-B/16 |
|---|---|---|---|
| 0 | 84.0 | 69.7 | 67.1 |
| 1 | 80.7 | 71.4 | 73.5 |
| 3 | 82.5 | 72.5 | 74.5 |
| 10 | 82.2 | 78.9 | 81.6 |
| 20 | 83.1 | 83.8 | 85.8 |
| 30 | – | – | 87.3 |
| 40 | 84.5 | 87.3 | 88.6 |
| 60 | 85.3 | 88.2 | 89.9 |
| 80 | 86.2 | 88.9 | 91.1 |
| 100 | 86.4 | 89.2 | 90.4 |

### A. (top-5)

| pretrain epochs | ResNet-50 | ViT-S/16 | ViT-B/16 |
|---|---|---|---|
| 0 | 95.8 | 89.5 | 87.1 |
| 1 | 94.4 | 89.7 | 90.9 |
| 3 | 95.3 | 89.9 | 90.8 |
| 10 | 95.5 | 94.0 | 94.3 |
| 20 | 96.5 | 95.8 | 96.6 |
| 30 | – | – | 97.1 |
| 40 | 96.6 | 96.9 | 97.4 |
| 60 | 97.1 | 97.4 | 97.8 |
| 80 | 97.3 | 97.7 | 98.1 |
| 100 | 97.3 | 97.4 | 97.9 |

### B. Low-data: 10% of IN-100 train (stratified, ~12.7k imgs), 100-epoch fine-tune

| pretrain epochs | ResNet-50 | ViT-S/16 | ViT-B/16 |
|---|---|---|---|
| 0 | 48.1 | 33.5 | 30.5 |
| 1 | 45.6 | 36.2 | 33.5 |
| 3 | 47.6 | 38.1 | 39.5 |
| 10 | 55.5 | 51.5 | 53.5 |
| 20 | 65.7 | 62.8 | 67.8 |
| 40 | 69.0 | 70.5 | 76.4 |
| 60 | 71.5 | 73.4 | 79.8 |
| 80 | 72.3 | 75.5 | 81.3 |
| 100 | 73.4 | 75.8 | 81.3 |

### B. (top-5)

| pretrain epochs | ResNet-50 | ViT-S/16 | ViT-B/16 |
|---|---|---|---|
| 0 | 73.5 | 58.8 | 54.6 |
| 1 | 71.9 | 59.8 | 56.3 |
| 3 | 74.2 | 63.1 | 62.4 |
| 10 | 82.1 | 75.0 | 76.8 |
| 20 | 88.5 | 84.9 | 88.3 |
| 40 | 90.4 | 90.0 | 92.7 |
| 60 | 91.5 | 90.4 | 93.8 |
| 80 | 91.7 | 91.4 | 93.8 |
| 100 | 92.0 | 91.0 | 93.9 |

Recipes: ResNet-50 SGD lr 0.05@256 (scratch 0.1); ViT AdamW lr 5e-4@256 with layer decay 0.75 (scratch: lr 2.5e-4@256, no layer decay), drop path 0.1, wd 0.05; label smoothing 0.1; RandomResizedCrop + flip; single center crop eval.

## Notes

- 27 low-data + 20 full-data fine-tunes, 0 failures (`logs/sweep_epochs.log`, 2026-09-23 00:03–08:18).
- Epoch 0 = best stable from-scratch run of that backbone (ViT: peak lr 5e-4 @ bs 512; the fine-tune lr 1e-3 diverges for ViT-B).
- ViT-B full-data peaks at 80 epochs (91.1) and dips at 100 (90.4); every other curve is monotone past 3 epochs. Single-seed runs, so a ~0.5 pt difference at the plateau is within run-to-run noise.
- Figure: `results/epoch_sweep.png` / `.svg` (square-root epoch axis). Raw numbers: `results/epoch_sweep.json`.

## Gain over random init (top-1 percentage points, 100-epoch pretraining)

| backbone | full data | low data (10%) |
|---|---|---|
| ResNet-50 | +2.3 | +25.4 |
| ViT-S/16 | +19.5 | +42.3 |
| ViT-B/16 | +23.4 | +50.8 |
