# I-JEPA with Diffusion

ImageNet-1k에서 I-JEPA로 self-supervised 사전학습을 할 때, 확산 모델(LightningDiT)로 실제 이미지를 다시 생성한 결과를 증강으로 쓰는 실험입니다.
평가는 ImageNet-100 분류로 합니다.

## 방법
- **재생성 쌍 (`d4`)**: 실제 학습 이미지를 LightningDiT-XL/1 + VA-VAE로 t\*=0.35까지 노이즈를 섞은 뒤 라벨 없이(비조건) 다시 생성합니다.
  JEPA의 context와 target 중 한쪽에 재생성본을 넣어, 생성기가 바꾸는 세부(질감, 글자 등)에 흔들리지 않는 표현을 학습합니다. 추가 이미지나 라벨은 쓰지 않습니다.
- **다중 버전 (`d8`, `d19c`)**: 실제 이미지와 여러 재생성본이 각각 context가 되어, 실제 이미지의 같은 target을 예측합니다.
- 변형별 설명과 전체 결과는 `results/variants.md`에 있습니다.

## 구성
| 경로 | 내용 |
|---|---|
| `ijepa/` | 사전학습 코드. `train_jepa_v2.py`(변형 학습기), `synth_data.py`(재생성 데이터 로더), `vit.py`, `models.py` |
| `synth/` | LightningDiT 샘플링(`ldit.py`), 실제 이미지 재생성(`sdedit_real.py`, `sdedit_region.py`) |
| `eval/` | ImageNet-100 평가 (kNN, linear probe, fine-tune) |
| `scripts/` | 실행·스윕·집계 스크립트 |
| `results/` | 실행별 `result.json`과 평가 로그, 요약 표 |
| `logs/` | 사전학습 로그 (체크포인트와 생성 데이터는 저장소에 없음) |
| `docs/` | 발표 자료, 연구일지 |

## 실행
```bash
# 1. 실제 학습 이미지 재생성 (t*=0.35) 후 d4 사전학습·평가
setsid nohup scripts/sdedit_chain.sh >> logs/sdedit_chain.log 2>&1 < /dev/null &

# 2. 변형 스크리닝: ViT-S/16, 40 ep 사전학습 → IN-100 fine-tune(전체, 10%)
VARIANTS="d4 d8" setsid nohup scripts/sweep_variants.sh >> logs/sweep_variants.log 2>&1 &

# 3. 100 ep 사전학습 + 평가
VARIANT=d4 ARCHS="vits:vit_small_patch16_224" setsid nohup scripts/final_variant.sh > logs/final_variant.log 2>&1 &
```
LightningDiT 코드는 공식 저장소, 가중치는 `/dataset/pretrained_weight/LightningDiT/`를 씁니다.

## 평가
- ImageNet-100 val(5,000장) top-1 정확도입니다.
- **FT**: IN-100 학습셋 전체로 50 ep fine-tune합니다.
- **10%**: 클래스별로 10%씩 뽑은 부분집합(약 12.7k장)으로 100 ep fine-tune합니다.
- 모든 실행은 seed 1개입니다.

## 결과 (ViT-S/16)
**100 ep 사전학습**
| 방법 | FT | 10% |
|---|---|---|
| I-JEPA | 89.18 | 75.82 |
| 개선 recipe (`v1`) | 90.10 | 78.08 |
| + 재생성 쌍 t\*=0.35 (`d4`) | 90.38 | **79.72** |
| + 재생성 쌍 t\*=0.5 (`d6`) | 90.02 | 79.20 |
| 다중 버전 context (`d8`) | **90.56** | 79.14 |

**40 ep 스크리닝** (전체 목록은 `results/variants.md`)
| 방법 | FT | 10% |
|---|---|---|
| I-JEPA | 86.08 | 66.50 |
| `v1` | 86.86 | 69.54 |
| `w5` (`v1` + 약한 등방 정규화) | 87.12 | 71.00 |
| `d4` | 87.42 | 72.58 |
| `d8` | 88.58 | 74.42 |
| `d19c` (실제 + 재생성 4개를 한 배치에) | 88.88 | 76.28 |
| `d20` (`d19c` + 버전 간 InfoNCE) | **89.04** | **76.36** |

다른 백본(ViT-B/16, ResNet-50) 결과는 `results/summary_all.md`와 `results/final_comparison.md`에 있습니다.
