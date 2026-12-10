# ImageNet-100 evaluation

checkpoint: `logs/ijepa_vits/last.pth`

| protocol | top-1 | top-5 | note |
|---|---|---|---|
| fine-tune (I-JEPA init, final) | 89.18 | 97.38 | 50 ep, best 89.18 @ep44 |
| fine-tune (random init, same recipe) | 68.42 | 88.42 | 50 ep, best 68.42 @ep49 |
| fine-tune (random init, lr5e-4) | 69.68 | 89.46 | 50 ep, peak lr 0.0005, best 69.68 @ep49 |
