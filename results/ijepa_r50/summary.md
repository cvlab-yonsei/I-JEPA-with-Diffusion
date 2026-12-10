# ImageNet-100 evaluation

checkpoint: `logs/ijepa_r50/last.pth`

| protocol | top-1 | top-5 | note |
|---|---|---|---|
| kNN k=20 (random-init backbone) | 9.26 | 23.02 | reference |
| kNN k=10 (frozen I-JEPA backbone) | 50.14 | 73.70 | center-crop features |
| kNN k=20 (frozen I-JEPA backbone) | 50.04 | 75.76 | center-crop features |
| kNN k=100 (frozen I-JEPA backbone) | 47.94 | 77.38 | center-crop features |
| linear probe (frozen) | 65.44 | 87.50 | 50 ep, best 65.70 @ep44 |
| fine-tune (I-JEPA init) | 86.38 | 97.28 | 50 ep, best 86.42 @ep44 |
| fine-tune (random init, same recipe) | 84.04 | 95.80 | 50 ep, best 84.04 @ep49 |

## kNN (k=20) vs. pretraining epoch — EMA target encoder, IN-100 val

| checkpoint | top-1 | top-5 |
|---|---|---|
| random init | 9.26 | 23.02 |
| epoch 3 | 11.78 | 28.00 |
| epoch 10 | 29.04 | 53.34 |
| epoch 20 | 40.52 | 67.64 |
| epoch 40 | 46.56 | 72.66 |
| epoch 60 | 49.88 | 76.84 |
| epoch 80 | 50.06 | 75.86 |
| epoch 100 (final) | 50.04 | 75.76 |

## Notes

- Pretraining: I-JEPA (CNN adaptation, 7x7 token grid) on ImageNet-1k train, ResNet-50, 100 epochs, total batch 2048, 4x RTX PRO 6000; ~3.0 min/epoch (~6.8k img/s), 2026-09-21 17:50 → 23:03.
- The run hit a CUDA 'launch timed out' error on rank 2 during epoch 96 (22:48); it was resumed from the epoch-95 checkpoint (`last.pth`) and finished epochs 96–99 normally (loss flat at 0.1885, lr at cosine tail).
- Pretraining loss: 0.458 (start) → 0.206 (ep 3) → peak 0.220 (ep 14, end of warmup) → 0.1885 (ep 99). Collapse indicators stayed healthy (z_std ≈ 0.017, h_std ≈ 0.92–0.98).
- Linear probe / fine-tune / scratch use `eval/classify.py` defaults (see README). Val = 5,000 images (50 per class), single center crop.
