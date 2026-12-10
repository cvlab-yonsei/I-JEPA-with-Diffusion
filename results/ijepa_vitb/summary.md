# ImageNet-100 evaluation

checkpoint: `logs/ijepa_vitb/last.pth`

| protocol | top-1 | top-5 | note |
|---|---|---|---|
| kNN k=20 (random-init backbone) | 7.36 | 19.66 | reference |
| fine-tune (I-JEPA init, pretrain epoch 30) | 87.32 | 97.06 | 50 ep, best 87.32 @ep39 |
| fine-tune (I-JEPA init, pretrain epoch 60) | 89.88 | 97.80 | 50 ep, best 89.88 @ep49 |
| fine-tune (I-JEPA init, final) | 90.42 | 97.94 | 50 ep, best 90.58 @ep44 |
| fine-tune (random init, same recipe) | 29.48 | 57.48 | 50 ep, best 29.48 @ep49 |
| fine-tune (random init, lr5e-4) | 67.06 | 87.06 | 50 ep, peak lr 0.0005, best 67.32 @ep39 |
