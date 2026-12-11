# -*- coding: utf-8 -*-
"""Content of the three research journals. Markup per body line:
'# ' heading, '## ' subheading, '- ' item, '* label|rest' item with bold label, '> ' sub-item, '' blank, plain = body."""

A = dict(
    file="연구일지_1_데이터구축_IJEPA재현.hwp",
    date="2026. 09. 23.",
    title="I-JEPA 자기지도 사전학습 재현 및 사전학습 에폭별 성능 분석",
    overview="ImageNet-1k/100, COCO, VOC 데이터셋을 구축하고 I-JEPA를 ResNet-50, ViT-S/16, ViT-B/16에 재현한 뒤 사전학습 에폭에 따른 ImageNet-100 fine-tuning 성능 변화를 측정함",
    keyword="자기지도학습, I-JEPA, ImageNet, ViT, ResNet-50, Fine-tuning",
    body="""\
# 1. 기술 조사
자기지도학습(Self-Supervised Learning) 방법을 대조 학습, 마스크 복원, 잠재 공간 예측의 세 갈래로 나누어 대표 논문을 정리하였음.
- 대조 학습(SimCLR, MoCo v3, DINO): 같은 이미지에서 만든 두 증강 view의 표현을 가깝게 학습함. 성능이 색 변환, crop 등 사람이 설계한 증강에 크게 의존함.
- 마스크 복원(MAE, BEiT): 가려진 패치의 픽셀을 복원함. 증강 의존도는 낮으나 픽셀 수준의 세부까지 맞추느라 의미 정보 학습이 비효율적이라는 지적이 있음.
- 잠재 공간 예측(I-JEPA, data2vec): 가려진 영역의 픽셀 대신 target encoder가 만든 표현을 예측함. I-JEPA(Assran et al., CVPR 2023)는 context block 하나로 target block 4개의 표현을 예측하고, target encoder는 context encoder의 EMA로 갱신함.
공식 구현 코드를 분석하여 마스킹 규칙(target block 크기 15~20%, 종횡비 0.75~1.5, context block 85~100%에서 target 영역 제거), 폭이 좁은 ViT predictor, EMA 계수 0.996→1.0 스케줄, smooth L1 손실 등 재현에 필요한 세부 사항을 정리하였음. CNN에 적용할 때는 7×7 특징 격자(32픽셀 단위)에서 마스킹하고 가려진 입력을 0으로 채우는 방식으로 변형하기로 함.
# 2. 데이터셋 수집 및 구축
- ImageNet-1k(ILSVRC2012): 사전학습용으로 학습 1,281,167장(140GB), 검증 50,000장(6.4GB)을 확보함. Hugging Face 저장소는 접근 승인이 필요해 403 오류가 발생하여 공식 서버에서 직접 내려받음. 공식 서버는 연결당 약 7MB/s, 전체 약 10MB/s로 제한되어 있어 Range 요청 기반 병렬 다운로더를 작성하고, 단계별 완료 표시를 두어 중단 후 재개가 가능하도록 함. 전 파일 MD5를 검증하였으며 학습 tar(138GB)에 약 4시간이 소요됨.
- ImageNet-100 및 기타: CMC 논문의 100개 클래스 목록을 JSON으로 정리하여 평가용 부분집합을 구성하고(검증 5,000장), 적은 라벨 조건 평가를 위해 클래스 비율을 유지한 10% 부분집합(약 12.7k장)도 만듦. 이후 검출·분할 전이 실험을 위해 COCO 2017(학습 118,287장, 검증 5,000장)과 Pascal VOC 2012(trainval 17,125장, 분할 마스크 2,913장)를 받음. VOC 공식 서버는 약 40KB/s로 매우 느려, MD5가 동일함을 확인한 미러(약 10MB/s)를 사용함.
# 3. 구현 및 실험 설정
- 코드 구성: 데이터 로더, 마스크 collator, encoder/predictor, 학습 루프, 평가(kNN, linear probe, fine-tuning, scratch)를 모듈로 나누어 구현함.
- 학습 환경: RTX PRO 6000 4장, 전체 배치 2048, AdamW(lr 1.5e-3, weight decay 0.05), warmup 10 epoch, 100 epoch 사전학습. ResNet-50 기준 초당 약 4,000장, epoch당 5~6분 소요.
- ViT 구현: 토큰 인덱스 기반 마스킹으로 바꾸고 ViT-S는 predictor 깊이를 6으로 설정함. fine-tuning에는 layer decay 0.75와 drop path 0.1을 적용함.
- 96 epoch에서 GPU 한 장의 CUDA 시간 초과 오류로 학습이 멈추었으나, 매 epoch 저장한 체크포인트에서 자동 재개되도록 하여 손실 없이 이어감.
# 4. 실험 결과 (ImageNet-100 검증 top-1)
- ResNet-50: fine-tuning 86.4% (무작위 초기화 84.0%), linear probe 65.4%, kNN 50.0%
- ViT-S/16: fine-tuning 89.2% (무작위 초기화 69.7%)
- ViT-B/16: fine-tuning 90.4% (무작위 초기화 67.1%), 80 epoch 체크포인트에서 최고 91.1%
사전학습 에폭(1, 3, 10, 20, 40, 60, 80, 100)별로 총 47회의 fine-tuning을 수행함. ViT-S는 사전학습 없이 69.7%에서 3 epoch 72.5%, 20 epoch 83.8%, 40 epoch 87.3%, 100 epoch 89.2%로 꾸준히 올랐음. 라벨을 10%만 쓰는 조건에서는 ViT-S가 33.5%에서 75.8%로, ViT-B가 30.5%에서 81.3%로 올라 사전학습 효과가 전체 데이터 조건보다 약 10배 크게 나타남.
# 5. 고찰 및 향후 계획
- 1~3 epoch만 사전학습한 가중치는 ResNet-50에서 오히려 무작위 초기화보다 낮았고(80.7%, 82.5%), ViT가 ResNet을 앞지르는 시점은 약 20 epoch였음.
- 구현 점검 중 마스크 크기를 이미지마다 따로 뽑아 배치 최소값으로 잘리면서 context 토큰이 공식 설정보다 적게 남는 현상(196개 중 약 44개)을 확인함. 다음 단계에서 공식 구현과의 차이를 바로잡고 JEPA 학습 방식 개선 실험을 진행할 예정임.
""")

B = dict(
    file="연구일지_2_JEPA학습방식개선.hwp",
    date="2026. 09. 28. ~ 10. 01.",
    title="JEPA 학습 방식 개선: 마스킹 구현 수정과 정규화·예측기 변형 비교",
    overview="공식 I-JEPA와 다른 두 가지 구현을 바로잡고, 표현 정규화·predictor 구조·입력 view 등 10여 개 변형을 ViT-S 40 epoch 조건에서 비교함",
    keyword="JEPA, 마스킹 전략, SIGReg, LeJEPA, data2vec, Predictor, Ablation",
    body="""\
# 1. 배경 및 목표
지난주 재현한 I-JEPA(ViT-S 89.2%)의 코드를 공식 구현과 대조한 결과 두 가지 차이를 확인함.
- 첫째, target block 크기를 이미지마다 따로 뽑아 배치에서 가장 작은 context에 맞춰 토큰을 잘라야 했고, 그 결과 context 토큰이 평균 44개로 공식 설정(약 52개)보다 적었음.
- 둘째, target block 4개를 predictor 하나의 시퀀스에 넣어 서로 attention이 가능했기 때문에, 한 block을 옆 block 정보로 복원하는 지름길이 생김.
이번 주에는 이 차이를 고친 기준 모델을 만들고, 최근 제안된 아이디어를 더해 성능을 높이는 것을 목표로 함.
# 2. 실험 설계
모든 변형을 하나의 학습 코드에 옵션으로 넣어 같은 조건에서 비교함. 비용을 줄이기 위해 ViT-S/16을 ImageNet-1k에서 40 epoch만 사전학습하고, ImageNet-100 전체 fine-tuning과 라벨 10% fine-tuning으로 평가함. 변형 하나당 사전학습과 평가에 2~3시간이 소요됨. 평가 스크립트는 체크포인트에서 register·LayerScale 사용 여부를 자동으로 읽도록 하여 변형마다 설정을 따로 만들 필요가 없게 함.
- v1 (구현 수정): 마스크 크기를 배치 단위로 한 번만 뽑고(위치는 이미지별), target block을 각각 따로 예측함.
- v2 (LeJEPA식 정규화): LeJEPA(Balestriero & LeCun, 2025)의 SIGReg를 참고해 context 표현이 등방성 가우시안을 따르도록 공분산 기반 정규화를 가중치 0.1로 추가함.
- v3 (register + LayerScale): register 토큰 4개와 LayerScale(초기값 1e-4)을 적용함.
- v4 (data2vec식 target): 마지막 4개 block 출력의 평균을 target으로 사용함.
- w1~w5 (2차): MLP projector(w1), 색 변환한 context view(w2), cross-attention predictor(w3), context 토큰을 배치 평균 길이로 맞춤(w4, 55→89개), 정규화 가중치를 0.01로 낮춤(w5).
# 3. 실험 결과 (IN-100 full / 10%, top-1 %)
- baseline 86.1 / 66.5, v1 86.9 / 69.5, v2 74.2 / 45.4, v3 81.6 / 57.2, v4 84.9 / 65.4
- w1 79.8 / 53.8, w2 87.0 / 71.0, w3 86.3 / 68.6, w4 86.6 / 70.4, w5 87.1 / 71.0
1차에서는 구현을 고친 v1만 성능이 올랐음. v1을 100 epoch로 다시 학습한 결과 ViT-S 90.1 / 78.1(기존 89.2 / 75.8), ViT-B 90.7 / 81.8(기존 90.4 / 81.3)로 두 모델 모두 기존 재현을 넘었음. 2차에서는 정규화 가중치를 1/10로 낮춘 w5가 87.1 / 71.0으로 가장 좋았음.
# 4. 분석
- v2는 정규화 항이 8 epoch 만에 하한까지 떨어진 뒤 남은 학습 내내 표현을 강하게 묶어 둠. 같은 아이디어도 가중치 0.01(w5)에서는 도움이 되어, 표현을 강하게 제약하는 방식은 JEPA의 예측 과제와 충돌한다고 판단함.
- v3는 LayerScale 1e-4가 residual 경로를 거의 0에서 시작하게 만들어 40 epoch 안에 회복하지 못함. w1은 손실이 투영 공간에서 계산되어 backbone 표현이 덜 학습됨.
- v4는 v1보다 약 2%p 낮음. 40 epoch에서는 teacher가 충분히 학습되지 않아 중간 층 표현의 target 품질이 낮았던 것으로 추정함.
- w4는 context 토큰을 늘리자 v1보다 좋아져, v1의 향상 중 일부가 context 양 증가(44개→52개)에서 왔다는 해석을 뒷받침함.
- w2·w4·w5를 묶은 조합 x1(86.3 / 67.4), x2(86.6 / 68.4)는 개별 변형보다 낮아 효과가 더해지지 않음. 색 변환을 GPU로 옮긴 w2g(86.6 / 68.6)는 배치 전체에 같은 blur 강도와 변환 순서를 쓰면서 다양성이 줄어 w2를 재현하지 못함.
# 5. 고찰 및 향후 계획
성능 향상은 새로운 기법보다 구현의 정확성에서 더 많이 나왔음. 다음 단계로 표현을 직접 제약하는 대신 예측 과제 자체를 바꾸는 방향(다른 이미지 토큰 섞기, 잠재 공간 rollout, 예측이 어려운 토큰에 가중치 주기 등)을 w5 위에서 시도할 예정임. ViT-B의 향상(+0.3)은 원본 학습의 epoch별 최고치(91.1)를 감안하면 노이즈 범위에 가까워, 당분간 비용이 적은 ViT-S 중심으로 진행함.
""")

C = dict(
    file="연구일지_3_생성모델기반증강.hwp",
    date="2026. 11. 17. ~ 11. 24.",
    title="확산 생성 모델(LightningDiT)을 활용한 JEPA 사전학습용 view 생성",
    overview="ImageNet 학습 이미지 128만 장 전체를 LightningDiT로 재생성(SDEdit)하여 실제·재생성 쌍을 학습에 사용하고, 변형 강도·커리큘럼·다중 버전·대조 손실을 비교함",
    keyword="Diffusion Model, LightningDiT, SDEdit, Synthetic Data, Data Augmentation, JEPA",
    body="""\
# 1. 연구 배경
손실 가중(GRPO 방식), 예측기 변형 등 학습 목적 함수를 바꾸는 시도가 기준 모델(w5, 87.1 / 71.0)을 의미 있게 넘지 못하여 학습 데이터 쪽으로 방향을 바꿈. 생성 모델로 기존 증강으로는 만들 수 없는 새로운 view를 만들어 JEPA의 context/target으로 사용하는 방법을 연구함.
# 2. 관련 기술 조사
- 합성 데이터 활용: 확산 모델로 만든 ImageNet 합성 이미지가 분류 학습에 도움이 된다는 보고(Azizi et al., 2023; He et al., ICLR 2023)와, 같은 프롬프트로 만든 여러 장을 서로 positive로 쓰는 StableRep(Tian et al., NeurIPS 2023)을 검토함.
- DA-Fusion(Trabucco et al., ICLR 2024): 확산 모델로 실제 이미지를 변형해 분류 학습의 증강으로 사용함. 자기지도 사전학습의 view 생성에 적용한 사례는 드묾.
- SDEdit(Meng et al., ICLR 2022): 실제 이미지에 노이즈를 일부 더한 뒤 확산 모델로 복원하면 구도와 의미는 유지되고 질감·세부만 바뀜. 노이즈 시작 시점 t*로 변형 강도를 조절함.
- 생성기: ImageNet 256×256 클래스 조건부 생성 최상위권인 LightningDiT-XL/1과 VA-VAE(f16, 32채널 잠재 공간; Yao et al., CVPR 2025)를 선정하고, 공개 가중치로 샘플링 코드를 구성함(Euler 32 step, CFG 6.7).
# 3. 데이터 생성
- 합성 풀: 클래스당 640쌍, 총 64만 쌍(37GB)을 생성함. 각 쌍은 한 샘플과 이를 다시 노이즈 입혀 만든 형제(sibling) 이미지로 구성함.
- 실제 이미지 재생성: 학습 이미지 1,281,167장 전체를 256×256 중앙 crop 후 VA-VAE로 인코딩하고 클래스 정보 없이 t*=0.35에서 복원함. GPU 4장으로 2시간 56분(GPU당 초당 28.5장), 37GB가 소요됨. 조건부와 무조건부 결과가 거의 같아 라벨을 쓰지 않는 무조건부 방식을 채택함.
- 변형 강도 비교용으로 t*=0.25(강), 0.5(약) 풀을 추가 생성함. 실제 이미지와의 평균 픽셀 차이는 33.6, 23.2로 t*=0.35(28.4)를 가운데 두고 거의 같은 간격이며, 0.25부터 물체 모양·개수가 바뀌기 시작하나 클래스는 유지됨을 확인함.
- 학습 시 실제 이미지와 재생성본에 같은 crop·flip을 적용해 토큰 위치가 정확히 대응하도록 하고, 실제 이미지 전처리가 LightningDiT의 중앙 crop 방식과 픽셀 단위로 일치함을 검증함.
# 4. 실험 결과 (ViT-S/16, 40 epoch, IN-100 full / 10% top-1)
- 기준: I-JEPA 86.1 / 66.5, w5 87.1 / 71.0
- d1(합성 이미지 50% 혼합) 86.5 / 68.8, d2(형제 쌍을 context/target으로 사용) 86.6 / 72.0
- d4(실제 이미지와 재생성본을 같은 crop으로 묶어 한쪽은 context, 다른 쪽은 target으로 사용, 샘플의 50%) 87.4 / 72.6
- d5(t*=0.25) 87.4 / 72.6, d6(t*=0.5) 87.7 / 71.7, d7(t*=0.5→0.35→0.25로 강해지는 커리큘럼) 87.5 / 72.4
- d8(원본과 재생성본 3개, 총 4개 버전을 모두 context로 넣어 같은 target 예측) 88.6 / 74.4
- d9(d4 + 다른 이미지의 target block을 negative로 쓰는 InfoNCE) 86.7 / 71.2
- d4를 100 epoch로 학습한 결과 90.4 / 79.7로, 개선 I-JEPA(90.1 / 78.1)와 원본 I-JEPA(89.2 / 75.8)를 모두 넘음.
# 5. 고찰 및 향후 계획
- 재생성 쌍은 픽셀 질감이 그대로 이어지는 것을 이용한 지름길을 막아, 라벨이 적은 조건(10%)에서 효과가 큼.
- 변형 강도는 full fine-tuning에는 거의 영향이 없고 10% 조건에서는 t*≤0.35가 유리했음. 커리큘럼은 고정 강도보다 나은 점이 없었음.
- 같은 이미지의 여러 버전이 같은 표현을 예측하도록 묶은 d8이 가장 큰 향상(d4 대비 +1.2 / +1.8%p)을 보임. 메모리 한계로 버전마다 forward/backward를 따로 수행하고 gradient를 누적했으며, 학습 시간은 d4의 약 2.1배임.
- InfoNCE는 5 epoch 만에 정답률 97%에 도달해 과제가 너무 쉬워졌고, 오히려 표현을 흐트러뜨려 성능이 떨어짐.
- 향후 d8을 100 epoch로 학습하여 최종 성능을 확인하고, 이미 만든 재생성 풀 3종(총 111GB)을 재사용해 버전 수와 강도 조합을 확장할 예정임.
""")
