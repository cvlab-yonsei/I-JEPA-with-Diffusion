# starlab-selfsupervised — I-JEPA (ResNet-50) on ImageNet-1k → ImageNet-100 classification

## 무엇을 하는가
1. **ImageNet-100 클래스 정의**: `imagenet100_classes.json` — CMC(Tian et al., 2019)의 표준 100 클래스 목록.
   index는 wnid 오름차순(torchvision ImageFolder 규약), 클래스명과 IN-1k 인덱스 포함.
2. **Self-supervised 사전학습**: ResNet-50을 ImageNet-1k train(1.28M장)에서 **I-JEPA**로 학습 (`ijepa/`).
3. **ImageNet-100 평가**: 사전학습된 backbone(EMA target encoder)을 IN-100 train(약 127k장)으로 튜닝하고
   IN-100 val(5,000장) top-1/top-5 측정 (`eval/`). kNN → linear probe → full fine-tune → (참고) random-init 베이스라인.

## I-JEPA를 CNN에 적용한 방식 (`ijepa/models.py`)
- ResNet-50의 마지막 feature map(224 입력 → 7×7×2048)의 각 셀을 ViT의 패치 토큰으로 취급.
- **마스킹**: 7×7 격자에서 I-JEPA multi-block 방식 — target 블록 4개(scale 0.15–0.2, aspect 0.75–1.5),
  context 블록 1개(scale 0.85–1.0)에서 target 셀 제외. 픽셀 단위로는 32×32 블록.
- **Context encoder**: context 외 영역을 0으로 지운 이미지를 입력 → 7×7 토큰.
- **Target encoder**: context encoder의 EMA(0.996→1.0 cosine). 원본 이미지 전체를 입력. 다운스트림에서는 이 encoder를 사용.
- **Predictor**: 6-layer, dim 384 transformer. context 토큰(투영) + mask 토큰(2D sin-cos 위치) → target 위치 특징 예측.
  context/target 외 셀은 attention에서 제외.
- **손실**: LayerNorm된 target 특징에 대한 smooth-L1 (공식 구현과 동일).
- 학습: AdamW, peak lr 1.5e-3 @ batch 2048(선형 스케일), warmup 10 ep, cosine → 1e-6, wd 0.05, bf16, torch.compile.
  증강은 RandomResizedCrop(0.3–1.0) + flip만 (I-JEPA와 동일하게 color aug 없음).
- 로그의 `z_std`/`h_std`는 collapse 지표(정규화 특징의 배치 방향 표준편차; 0에 가까우면 collapse).

## ViT 버전 (`ijepa/vit.py`, `ijepa/train_ijepa_vit.py`) — I-JEPA 본래 설정
- timm `VisionTransformer` 기반: class token 없음, 고정 2D sin-cos 위치 임베딩, 토큰별 LayerNorm 출력, depth-rescaled init.
- **마스킹은 토큰 인덱스**로 적용(`IndexMaskCollator`, 14×14 패치 격자): context encoder는 context 패치만 시퀀스로 처리하고
  마스크된 패치는 아예 보지 않음. 배치 내 토큰 수는 공식 구현처럼 배치 최소값으로 절단(무작위 부분집합).
- Predictor(`IndexPredictor`): [proj(context)+pos ; mask token+pos(target)] → transformer → target 슬롯 출력. dim 384,
  depth 12/heads 12 (ViT-B), depth 6/heads 6 (ViT-S).
- 공식 ViT-B/16 recipe: AdamW, lr 1e-3 @ 2048, warmup 15 ep(100 ep 기준), cosine → 1e-6, wd 0.04→0.4 cosine, EMA 0.996→1.0, bf16.
- IN-100 fine-tune/scratch는 MAE/I-JEPA 방식: AdamW, base lr 5e-4(@256), layer-wise lr decay 0.75(fine-tune), drop path 0.1, wd 0.05, warmup 5.
  linear probe는 ResNet과 동일(SGD, BN+Linear).
- 실행: `ARCH=vit_base_patch16_224 OUT=logs/ijepa_vitb RESULTS=results/ijepa_vitb scripts/run_pipeline.sh` (ARCH가 `vit*`이면 ViT trainer 자동 선택).
  `scripts/run_vit_chain.sh`는 ViT-B/16 → ViT-S/16을 순차 실행.

## 실행
```bash
# 전체 파이프라인 (ImageNet 준비 대기 → 사전학습 100 ep → IN-100 평가), 세션 독립 실행
EPOCHS=100 PRETRAIN_ARGS="--compile" setsid nohup scripts/run_pipeline.sh > logs/pipeline.log 2>&1 &
# ViT 체인 (ViT-B/16 → ViT-S/16)
setsid nohup scripts/run_vit_chain.sh > logs/pipeline_vit.log 2>&1 &

# 개별 실행
scripts/pretrain.sh --data /dataset/imagenet/train --out logs/ijepa_r50 --epochs 100 --compile --resume auto
python3 eval/knn.py --ckpt logs/ijepa_r50/last.pth --out results/ijepa_r50/knn.json
torchrun --standalone --nproc_per_node=4 eval/classify.py --mode linear   --ckpt logs/ijepa_r50/last.pth --out results/ijepa_r50/linear
torchrun --standalone --nproc_per_node=4 eval/classify.py --mode finetune --ckpt logs/ijepa_r50/last.pth --out results/ijepa_r50/finetune
torchrun --standalone --nproc_per_node=4 eval/classify.py --mode scratch  --out results/ijepa_r50/scratch
scripts/eval_all.sh logs/ijepa_r50/last.pth results/ijepa_r50   # 위 4개 + summary.md
```

## 평가 프로토콜 (`eval/classify.py` 기본값, lr은 batch 256 기준 선형 스케일)
| mode | 학습 대상 | epochs | bs(총) | lr | wd | 비고 |
|---|---|---|---|---|---|---|
| kNN | 없음 (frozen, center-crop 특징) | – | – | – | – | k=10/20/100, T=0.07 |
| linear | BN(affine 없음)+Linear head | 50 | 1024 | 0.1 | 0 | backbone eval 모드 고정 |
| finetune | 전체 | 50 | 256 | 0.05 | 5e-5 | label smoothing 0.1, warmup 3 |
| scratch | 전체 (random init) | 50 | 256 | 0.1 | 1e-4 | 동일 recipe 참고 베이스라인 |

## 결과 (2026-09-22, ImageNet-100 val, 전체 fine-tune 50 ep) — 상세는 `results/summary_all.md`
| backbone | params | 사전학습 | top-1 | top-5 |
|---|---|---|---|---|
| ViT-B/16 | 85.8M | I-JEPA 100 ep | **90.4** | 97.9 |
| ViT-B/16 | 85.8M | 없음 (random init, lr 5e-4) | 67.1 | 87.1 |
| ViT-S/16 | 21.7M | I-JEPA 100 ep | **89.2** | 97.4 |
| ViT-S/16 | 21.7M | 없음 (random init, lr 5e-4) | 69.7 | 89.5 |
| ResNet-50 | 23.5M | I-JEPA 100 ep | **86.4** | 97.3 |
| ResNet-50 | 23.5M | 없음 (random init) | 84.0 | 95.8 |

ViT-B 중간 체크포인트: 30 ep 87.3, 60 ep 89.9. ResNet-50 frozen 평가: kNN 50.0, linear probe 65.4 (ViT는 사용자 요청으로 fine-tune만 평가).

## 사전학습 epoch별 성능 (`scripts/sweep_epochs.sh` → `scripts/aggregate_epochs.py` → `results/epoch_sweep.md`)
- 체크포인트 {1, 3, 10, 20, 40, 60, 80, 100} epoch + random init(0)을 세 backbone 모두 전체 fine-tune으로 평가.
- 프로토콜 A: IN-100 전체 학습셋, 50 ep fine-tune (`results/<run>/finetune_ep<NNN>/`).
- 프로토콜 B: IN-100 학습셋의 10% 층화 부분집합(약 12.7k장), 100 ep fine-tune (`results/<run>/lowdata_ep<NNN>/`, `lowdata_scratch/`; `--train-frac 0.1`).
- 결과: `results/epoch_sweep.md`(표), `results/epoch_sweep.png`(그래프), `results/epoch_sweep.json`(원자료). 요약: 1~3 epoch 사전학습은 random init보다 손해, 10 epoch부터 이득, ViT는 20 epoch 전후에서 ResNet-50을 추월. 100 epoch 기준 이득은 전체 데이터에서 +2.3/+19.5/+23.4%p, 10% 데이터에서 +25.4/+42.3/+50.8%p (ResNet-50/ViT-S/ViT-B).

## JEPA 방법 개선 (`ijepa/train_jepa_v2.py`, `results/variants.md`, `results/final_comparison.md`)
공식 I-JEPA와 달랐던 두 지점(이미지별 마스크 크기 → 배치당 크기, target 4개 동시 예측 → 블록별 독립 예측)을 고친 것이 `v1`.
100 ep 사전학습 후 IN-100 fine-tune: ViT-S 89.2 → **90.1**, 10% 저데이터 75.8 → **78.1**; ViT-B 90.4 → **90.7**, 81.3 → **81.8**.
등방 가우시안 정규화(LeJEPA 계열), register+LayerScale, data2vec 다층 target은 40 ep 스크리닝에서 모두 손해였음.

## GRPO 스타일 손실 가중 (`ijepa/jepa_grpo.py`, 결과: `results/grpo.md`)
**결과(2026-11-15, 40 ep ViT-S)**: g1–g4 전체 데이터 86.6–87.0, 10% 데이터 69.0–69.8(fine-tune seed 3회 평균). w5는 사전학습 seed 0/1에서
87.1/86.4, 70.8/68.5로 seed만 바꿔도 10% 데이터가 2.3%p 움직임 → GRPO 변형은 모두 w5 범위 안, **효과 없음/판정 불가**.
fine-tune seed 잡음은 std ≤ 0.5%p로 작고 사전학습 seed 잡음이 지배적이므로, 1–2%p 차이를 가리려면 변형마다 사전학습 seed가 2개 이상 필요.
(`scripts/grpo_controls.sh`가 seed 반복을 실행, `scripts/aggregate_grpo.py`가 표 생성.)

잘 예측되지 않는 target에 가중치를 주기 위해 GRPO의 그룹 상대 advantage를 옮김. 이미지 하나 = 프롬프트, 그 이미지의 target 토큰(또는 4개 블록) = 롤아웃 그룹,
advantage = (오차 − 그룹 평균) / 그룹 표준편차 (stop-gradient, critic 없음), ±c clip, 가중치는 이미지마다 평균 1로 재정규화(손실 규모 불변), 강도 alpha는 warmup 동안 0에서 증가.
플래그: `--grpo token|block --grpo-form linear|exp --grpo-alpha --grpo-clip --grpo-wmin --grpo-warmup`. 변형 `g1`~`g4`(모두 w5 위). 로그의 `ess`는 유효 표본 비율(1 = 균일).
주의: 이 변형들의 로그 손실 값은 가중 평균이라 다른 변형의 손실과 직접 비교되지 않음.
실행 예: `VARIANTS="g1 g2 g3 g4" setsid nohup scripts/sweep_variants.sh >> logs/sweep_variants.log 2>&1 &`

## 확률적 다중 가설 예측기 + GRPO (`ijepa/jepa_sgrpo.py`, 변형 `s1`, `s2`)
한 조건(context + target 블록 위치)에서 G개의 예측을 뽑고, 그중 좋은 것을 뽑도록 sampler를 GRPO로 학습.
- 예측기 = 공유 trunk(앞 4층, 1회) + sampler π(ε|c)=N(μ(c), σ(c)²) (32차원 잠재 코드, 0 초기화 → N(0,I)에서 시작) + generator(뒤 2층, 코드마다 1회; ε를 target 슬롯에 더함).
- 기울기 3갈래(ε는 detach): ① generator·trunk·encoder ← relaxed WTA, `w=(1-η)·onehot(최소 오차)+η/G` (G=1이면 I-JEPA와 동일)
  ② sampler·trunk·encoder ← GRPO 정책 경사 `-A·log π(ε)`, `A = 그룹 평균 대비 상대 오차 이득`(std로 나누지 않음, Dr. GRPO) ③ sampler ← KL(π‖N(0,I)) (참조 정책).
- 출력 공간 가우시안 정책 + 오차 보상은 기대값이 회귀 기울기와 같아(σ→0) 의미가 없음 → best-of-G 목적 + 다봉 generator가 핵심.
- 플래그: `--sgrpo G --sg-depth --sg-code --sg-eta --sg-pg --sg-kl --sg-clip --sg-warmup`. s1 = w5 + G=4, pg 1.0; s2 = s1에서 pg 0(GRPO 제거 대조군).
- 로그: `err`(가설 평균 오차), `best`(최선 가설 오차), `gap`=(평균-최선)/평균, `div`(가설 간 거리), `kl`, `|A|`. 시작 시 gap≈0.5%로 가설이 거의 같음 — 커지지 않으면 w5와 같아짐.
- 비용: 예측기 약 2배, epoch당 5.8분(w5 3.5분), 메모리 53G/GPU.
- **결과(2026-11-16, 40 ep ViT-S, seed 1개)**: s1 86.0 / 67.1, s2 85.5 / 66.6 (전체 / 10%). w5 seed 0·1(87.1/86.4, 70.8/68.5)보다 모두 낮음 →
  다중 가설 + 최선 선택(WTA)이 손해. 예측기가 불확실성을 가설로 흡수(최선 가설 오차가 평균보다 7% 낮음)해 encoder에 걸리는 압력이 줄어든 것으로 해석.
  GRPO sampler(s1 − s2 = +0.5/+0.5)는 잡음 범위 안이라 판정 불가.

## LightningDiT 생성 이미지 활용 (`synth/`, `ijepa/synth_data.py`, 변형 `d1`–`d7`)
ImageNet-256으로 학습된 클래스 조건 생성기 LightningDiT-XL/1(800 ep, FID 1.35) + VA-VAE f16d32로 합성 풀을 만들어 JEPA 사전학습에 사용.
- 코드: 공식 저장소 `/home/data_sb/third_party/LightningDiT`(MIT), 가중치 `/dataset/pretrained_weight/LightningDiT/`.
  `synth/ldit.py`가 공식 샘플링 설정(선형 flow, velocity, Euler, timestep shift 0.3, CFG 6.7, CFG interval t≥0.125, 앞 3채널에만 CFG)을 그대로 재현.
  CFG가 꺼진 구간에서는 비조건 패스를 생략하고(결과 동일) bf16을 사용.
- 스텝 수: 같은 초기 노이즈에서 250 스텝 대비 잠재 상대 MSE가 100/64/48/32 스텝에서 0.0004/0.0014/0.0032/0.0055이고, 육안으로도 구분되지 않아 **32 스텝**을 사용.
  GPU당 약 7쌍/s이며 torch.compile은 이 모델에서 dynamo 오류가 나서 쓰지 않음.
- **형제 쌍(sibling)**: 각 샘플 a를 t*로 다시 노이즈를 섞고(`x = t*·a + (1−t*)·ε'`) 새 노이즈로 t=1까지 적분해 b를 만듦. a와 b는 생성기가 t* 이전에 정한 것(배치, 물체, 자세)은 같고, 그 뒤에 정하는 세부(질감, 글자, 작은 물체 배치)만 다름.
  t*=0.3이면 물체가 바뀌고(앵무새 종) t*≥0.5이면 거의 같아서 **t*=0.4**를 사용.
- 풀: 640k 쌍(클래스당 640, 클래스 균형), JPEG q95 256², `data/synth_ldit/img/<idx//10000>/<idx>_{a,b}.jpg`, 약 41 GB. 청크 단위로 이어서 생성할 수 있음(`manifest/*.json`).
- 학습(모두 w5 기반, 스텝 수는 실제 데이터만 쓰는 실행과 같음): `MixSampler`가 매 epoch의 `--synth-ratio` 비율을 풀에서 채우고, 풀은 고정된 무작위 순서로 순환해 모든 이미지를 고르게 사용.
  - `d1`: 비율 0.5, 합성 이미지 a를 일반 이미지처럼 사용(“데이터 추가” 대조군).
  - `d2`: d1 + **형제 타깃**: 합성 샘플은 context encoder가 한쪽 형제를, target encoder가 다른 쪽을 봄(같은 crop·flip이므로 토큰 위치가 대응). 예측기는 생성기가 다시 뽑아도 남는 내용만 맞힐 수 있어서, 수작업 augmentation 대신 생성기가 정의한 불변성을 학습하게 됨. 실제 이미지는 그대로.
  - `d3`: 비율 1.0(합성 전용).
  - 로그의 `real` / `synth`는 출처별 이미지당 손실의 epoch 평균.
- 실행: `NUM=640000 STEPS=32 TSTAR=0.4 VARIANTS="d1 d2 d3" setsid nohup scripts/synth_chain.sh >> logs/synth_chain.log 2>&1 &`
  (생성 로그 `logs/synth_gen_r{0..3}.log`, 이후 `scripts/sweep_variants.sh`).
- 주의:
  - 생성기는 ImageNet 라벨로 학습된 클래스 조건 모델이라, 풀의 클래스 균형과 클래스 원형성에 라벨 정보가 간접적으로 들어감(인코더는 라벨을 보지 않음).
  - VA-VAE는 학습 중 DINOv2 특징에 정렬되었음.
  - 합성 이미지는 256²라 0.3 면적 crop이 224로 약 1.6배 확대됨.
- 결과: `d1` FT 86.48 / 10% 68.84 (w5 두 seed 86.4–87.1 / 68.6–71.0 안), `d2` FT 86.60 / **10% 72.02** (전체 변형 중 10% 최고, w5 최고 seed보다 +1.0, d1보다 +3.2; seed 1개). `d3`는 사용자 판단으로 실행하지 않음.
- **`d4`: 실제 이미지의 생성기 재생성 쌍** (`synth/sdedit_real.py`, `SDEditPairDataset`, `scripts/sdedit_chain.sh`). 추가 이미지 없이 IN-1k 학습 이미지만 사용.
  - 재생성: 실제 이미지 1,281,167장 각각을 ADM center crop 256 → VA-VAE 인코딩(posterior mode) → t*까지 노이즈 → null class·CFG 없이(비조건, 라벨 미사용) t=1까지 적분 → 디코딩.
    `data/sdedit_ldit/img/<idx//10000>/<idx>.jpg`, idx는 정렬된 학습 목록의 위치, `manifest/*.json`에 `[idx, 상대 경로]`.
  - t* 선택: 실제 이미지에서는 t*=0.3/0.4/0.5/0.6일 때 잠재 상대 거리가 0.151/0.105/0.073/0.050(합성 형제보다 작음).
    d2의 형제 거리(0.128)에 맞춰 **t*=0.35**. 픽셀 평균 차이는 실제↔재생성 28.7, d2 형제 24.6 (0–255).
    클래스 조건(정답 라벨+CFG 6.7)과 비조건의 결과가 거의 같아서(거리 0.102 vs 0.105) 라벨을 쓰지 않는 비조건을 선택.
  - 학습: 각 샘플이 확률 `--sdedit-prob`(0.5)로 (실제 center crop, 재생성) 쌍이 되어 d2처럼 한쪽은 context, 다른 쪽은 target(순서 무작위, 같은 crop·flip). 나머지는 평소의 전체 이미지 random resized crop. 로그의 `plain` / `pair`는 각각의 이미지당 손실.
  - d2와의 차이: 실제 이미지 분포를 벗어나지 않고, 라벨을 쓰지 않으며, 생성기가 바꾼 디테일(질감, 얼굴, 글자)만 차이 남. 쌍 샘플은 이미지의 가운데 정사각형만 보고 256² 해상도.
  - 결과(2026-11-19): `d4` FT **87.42** / 10% **72.58**: 40 ep 변형 중 두 지표 모두 최고(이전 최고 FT n3 87.2, 10% d2 72.0; w5 두 seed 87.1/86.4, 71.0/68.6). seed 1개.
  - 실행: `WAIT_PID=<pid> setsid nohup scripts/sdedit_chain.sh >> logs/sdedit_chain.log 2>&1 < /dev/null &` (생성 로그 `logs/sdedit_gen_r{0..3}.log`, 약 42 GB).

- **`d5`–`d7`: perturbation 강도와 커리큘럼** (d4 기반, 쌍 확률 0.5, `scripts/tstar_chain.sh`).
  - 추가 재생성 풀: `data/sdedit_ldit_t025`(t*=0.25, 강), `data/sdedit_ldit_t050`(t*=0.5, 약). 기존 `data/sdedit_ldit`이 t*=0.35.
    6장 기준 잠재 상대 거리 0.182 / 0.125 / 0.073, 1000장 기준 실제↔재생성 픽셀 차이 33.6 / 28.4 / 23.2로 거의 같은 간격. t*=0.25부터 물체 모양·개수가 바뀌기 시작하지만 클래스는 유지(0.2도 비슷).
  - `d5`: t*=0.25 고정, `d6`: t*=0.5 고정.
  - `d7`: **커리큘럼**. `--sdedit`에 약→강 순서로 풀을 쉼표로 나열하면 `CurriculumSampler`가 epoch마다 수준 비율을 정함.
    위치 `(L−1)·epoch/(epochs−1)`이 첫 수준에서 마지막 수준까지 선형으로 이동하고, 두 수준 사이에서는 소수부만큼 샘플을 나눔(40 ep: ep 0 전부 0.5, ep 10 0.5/0.35 반반, ep 20 0.35, ep 30 0.35/0.25 반반, ep 39 전부 0.25).
    수준은 샘플 인덱스에 `level·n + k`로 실려 있어서 persistent worker에 상태를 넘길 필요가 없음. 로그에 `[curriculum] epoch e: level mix …`.
  - 생성 속도(GPU당): t*=0.5 약 37장/s, 0.35 28.5장/s, 0.25 약 25장/s.
  - 결과(2026-11-20): `d7` FT **87.50** / 10% 72.40 (d4 87.42 / 72.58과 사실상 같음, FT는 40 ep 변형 중 최고치). pretrain 마지막 loss는 d4보다 높음(0.227 vs 0.214, 마지막 epoch가 더 강한 t*=0.25 쌍이라 예상된 차이).
    `d5`(t*=0.25 고정) FT 87.40 / 10% 72.56 (pretrain 마지막 loss 0.233): d4와 같음. t*를 0.35→0.25로 세게 해도 이득·손해 없음.
    `d6`(t*=0.5 고정) FT **87.68** / 10% 71.74 (pretrain 마지막 loss 0.216): FT는 40 ep 변형 중 최고지만 10%는 약 0.8 낮음.
    정리: FT는 t* 0.25–0.5 전체에서 87.4–87.7로 평평하고, 10%는 t* ≤ 0.35(72.4–72.6)가 0.5(71.7)보다 나음. 커리큘럼(d7)은 고정 강도 대비 이득 없음. 두 지표 균형은 `d4`.

- **`d8`: 다중 버전 context** (2026-11-23, `SDEditMultiDataset`, `--mv`). 매 샘플이 실제 이미지(ADM center crop)와 세 재생성본(t*=0.5/0.35/0.25)을 같은 crop·flip으로 묶은 4개 버전. target encoder는 실제 이미지만 보고, 4개 버전이 각각 같은 mask의 context가 되어 **같은 target**을 회귀(손실은 4개 평균).
  메모리 때문에 버전마다 forward/backward를 따로 하고 gradient를 누적(DDP `no_sync`, 마지막 버전에서 all-reduce). 샘플은 uint8로 넘기고 GPU에서 정규화(float32 4장은 DataLoader 공유 메모리 초과). 버전별 손실을 `| real … t0.5 … t0.35 … t0.25 …`로 기록.
  d4와 달리 모든 샘플이 center crop 256 기반(전체 이미지 RandomResizedCrop 없음). 스텝당 context 연산이 4배라 40 ep에 d4의 약 3배 시간.
- **`d9`: negative와의 상대 비교** (`--nce 0.05 --nce-tau 0.1`, d4 기반). 예측한 target block(토큰 평균)이 자기 target block과 가장 가깝고 배치 안 다른 이미지의 target block(negative)과는 멀도록 block 단위 InfoNCE를 추가. 같은 이미지의 다른 block은 겹칠 수 있어 negative에서 제외. target은 stop-grad. 로그 `extra`=InfoNCE, `nce acc`=자기 block을 맞힌 비율.
  결과(2026-11-24 KST): `d8` FT **88.58** / 10% **74.42** (d4 87.42 / 72.58 대비 +1.2 / +1.8, 40 ep 변형 중 최고). 마지막 버전별 loss real 0.199 < t0.5 0.214 < t0.35 0.230 < t0.25 0.255.
  `d9` FT 86.74 / 10% 71.20 (d4보다 −0.7 / −1.4). InfoNCE 정답률이 5 ep에 97%, 20 ep에 99%로 금방 포화되고, 성능은 오히려 떨어짐.
  실행: `WAIT_PID=<pid> setsid nohup scripts/mv_chain.sh >> logs/mv_chain.log 2>&1 < /dev/null &` (d8, d9 40 ep 후 d6 100 ep).

- **100 epoch 확인 실행** (`scripts/long_chain.sh`, 2026-11-22 시작): `d4` 다음 `d6`을 ViT-S 100 ep로 사전학습하고 `final_v1_vits`와 같은 평가(full FT `--save-best`, 10% FT). 비교 대상: I-JEPA 89.2 / 75.8, v1 90.1 / 78.1. 결과 `results/final_{d4,d6}_vits/`, 로그 `logs/long_chain.log`. d6 100 ep는 2026-11-24 사용자 요청으로 epoch 61에서 중단했다가 2026-12-01 `scripts/delayed_chain.sh`로 epoch 62부터 재개(`--resume auto`).
  결과: `d4` 100 ep FT **90.38** / 10% **79.72**, `d6` 100 ep FT 90.02 / 10% 79.20 → 100 ep에서도 t*=0.35(d4)가 t*=0.5(d6)보다 양쪽 다 높음(+0.36 / +0.52).
  이어서 `d8` 100 ep(2026-12-01 15:36 UTC 시작, epoch당 11.5분): FT **90.56** / 10% 79.14 → FT는 ViT-S 최고(d4 대비 +0.18)지만 10%는 d4보다 0.58 낮음. 40 ep에서 d4 대비 +1.2 / +1.8이던 이득이 100 ep에서는 FT +0.2, 10% −0.6으로 줄어듦.
- **IN-100만으로 사전학습한 I-JEPA 베이스라인** (`scripts/in100_chain.sh`, 2026-12-02 등록, d8 100 ep 뒤 자동 시작): `logs/ijepa_vits`와 같은 recipe(`ijepa/train_ijepa_vit.py`, ViT-S, predictor depth 6)에 `--classes imagenet100_classes.json`으로 IN-100 100개 클래스 126,689장만 사용. 학습량 두 가지: 100 ep(같은 epoch, 6,100 step ≈ 1/10) / 1025 ep(61 step/ep × 1025 = 62,525 step ≈ IN-1k 100 ep의 62,500 step), warmup은 둘 다 전체의 15%. 평가는 베이스라인과 동일(full FT 50 ep, 10% FT 100 ep). 결과 `results/ijepa_vits_in100_ep{100,1025}/`, 로그 `logs/in100_chain.log`.
  - 100 ep 결과(2026-12-02): FT 75.36 / 10% 47.36. IN-1k 100 ep 베이스라인 89.18 / 75.82, 같은 step 수 근처의 IN-1k ep009 체크포인트(6,250 step, warmup 도중) 78.92 / 51.52, random init 69.68 / 33.48.
  - 1025 ep 결과(2026-12-02, IN-1k 100 ep와 step 수 동일): FT **87.20** / 10% **72.08** → IN-1k 100 ep(89.18 / 75.82)보다 −2.0 / −3.7. 사전학습 loss는 더 낮음(0.127 vs 0.158), collapse 지표(z_std 0.0475)는 동일 → 같은 연산량이면 IN-1k의 다양한 클래스·이미지가 IN-100 평가에도 이득.
  - 결과(2026-11-23): `d4` 100 ep FT **90.38** / 10% **79.72** (v1 100 ep 90.1 / 78.1, I-JEPA 89.2 / 75.8). `results/final_comparison.md`에 표 추가. `final_variant.sh`는 `AGG=0`이면 `results/final_comparison.md`를 다시 쓰지 않음(수기 설명이 지워지지 않게).

## 재생성 영역·개수·대조 학습 (변형 `d10`–`d20`, 40 ep ViT-S 스크리닝)
모든 수치는 IN-100 full FT top-1 / 10% FT top-1, seed 1개.

- **`d10`–`d15`: 일부 영역만 재생성** (`synth/sdedit_region.py`, `SDEditRegionPairDataset`, `--region`). 이미지마다 고정된 계획(`region_plan`: 16 px 정렬 224 crop + 6×6 토큰 target block 4개)을 쓰고,
  `LDiTSampler.branch_region`으로 잠재 토큰 일부만 다시 노이즈를 섞어 적분(나머지 토큰은 실제 잠재의 flow 경로에 고정, replacement 방식 inpainting).
  같은 계획·같은 방향에서 재생성 영역만 바꾼 3×3 표:

  | 방향 \ 재생성 영역 | target만 | target 외 전부 | 전체 |
  |---|---|---|---|
  | context 실제 → target 재생성 | d10 85.94 / 69.18 | d14 86.32 / 71.48 | d10c 87.14 / 71.64 |
  | context 재생성 → target 실제 | d15 86.38 / 67.62 | d11 86.80 / 69.34 | d11c 86.84 / 69.80 |
  | 쌍마다 무작위 | d13 86.08 / 69.02 | d12 87.42 / 70.84 | d12c 87.16 / 71.36 |

  같은 행 안에서 부분 재생성은 전체 재생성보다 나은 경우가 없고, target만 재생성하면 모든 방향에서 가장 낮음.
- **`d16`: 이미지당 재생성 개수 K** (`--sdedit-copies`, 노이즈 seed 0..K−1, 쌍마다 하나를 무작위 선택, 나머지는 d4와 동일; `scripts/regen_count_chain.sh`).
  K=1(d4) 87.42 / 72.58, K=2 87.66 / 72.96, K=4 87.30 / 72.82 → 일관된 경향 없음.
- **`d19`, `d19c`, `d20`: 다중 버전 배치 + 대조 학습** (`--mv`, `--mv-nce`). 한 배치에 실제 이미지와 재생성 4개(t*=0.35, seed 0–3)를 함께 넣어 N·(1+4)장.
  - `d19c`(대조 없음): **88.88 / 76.28** — 40 ep 스크리닝 최고.
  - `d19`(d19c + 같은 원본의 버전끼리 positive인 전역 InfoNCE, 가중치 0.05, gradient caching): 43.14 / 18.16으로 붕괴. 버전들이 crop·flip·색·배치를 공유해서 1 epoch에 정답률 1.0, JEPA loss가 0으로 떨어지는 지름길 학습.
  - `d20`(d19 + 대조 입력에만 버전별 독립 random resized crop·flip·color jitter, 토큰 절반, MLP head 256): 89.04 / 76.36 → 붕괴는 막았지만 d19c 대비 이득 없음(+0.16 / +0.08).
- **d4 fine-tune 가중치 재생성** (2026-12-09): `logs/jepa_v2_d4/backbone_last.pth`를 같은 프로토콜에 `--save-best`로 다시 fine-tune → top-1 87.42 재현, `results/jepa_v2_d4/finetune_savebest/best.pth`(저장소에는 미포함).

## 저장 공간 정책 (2026-10-13 정리)
- 완료된 사전학습 실행은 `backbone_last.pth`(EMA target encoder)만 남김. 재평가는 `--ckpt logs/<run>/backbone_last.pth`로 가능(`eval/common.py`가 일반 state dict도 읽음).
- `last.pth`(optimizer 포함, 재개용)는 미완료 실행(`jepa_v2_n1`, `jepa_v2_x3`)에만 남아 있음. 스윕 스크립트는 평가까지 끝난 실행의 `last.pth`를 자동 삭제.
- 중간 epoch는 백본만 저장(`backbone_epNNN.pth`); 전체 상태가 필요하면 `--keep-full-ckpts`. epoch별 백본은 `ijepa_r50`, `ijepa_vits`, `ijepa_vitb`에만 보존(epoch 곡선의 원본).
- fine-tune 가중치(`best.pth`)는 `--save-best`일 때만 저장(대표 실행: `eval_all.sh`, `final_variant.sh`). 보존된 것은 ijepa_r50/vits/vitb, final_v1_vits/vitb의 `finetune/best.pth`.

## 산출물
- `logs/ijepa_r50/` — `train.log`, `last.pth`(전체 상태, resume용), `ep*.pth`, `backbone_*.pth`(torchvision resnet50에 바로 로드 가능한 target encoder)
- `results/ijepa_r50/` — `knn_random.json`, `knn_ep002.json`(초기 collapse 점검), `knn.json`, `linear/`, `finetune/`, `scratch/`, **`summary.md`**
- `logs/pipeline.log` — 파이프라인 전체 로그

## 데이터 (`/dataset`)
- `/dataset/imagenet/{train,val}/<wnid>/*.JPEG`, `meta.bin` — `torchvision.datasets.ImageNet(root='/dataset/imagenet')` 호환
- `/dataset/coco`, `/dataset/pascal_voc` — 각 폴더의 `download.sh` 참고
