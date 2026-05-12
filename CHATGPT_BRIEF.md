# Kaggle Edge AI Challenge — 현황 브리핑 & 조언 요청

ChatGPT에게 — 아래 상황을 검토하고, **검증된 ML 기법 중에서 우리가 놓친 leverage가 있는지** 판단해줘. 휴리스틱한 제안 말고, mechanism이 설명되는 것 위주로.

---

## 1. 대회 환경

**대회**: 2026-1 Machine Learning In Practice (Kaggle Edge AI Challenge)
**과제**: NEU-DET steel surface defect 6-class classification
**클래스**: `crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches`

### 데이터
- Train: 1440장 (240/class)
- Validation (open): 180장 (30/class)
- Hidden test: 180장 (private, 동일 6-class)
- 원본 NEU-DET 200×200 grayscale → RGB로 stack된 jpg

### Kaggle 환경
- **CPU only** (AMD EPYC 7B12, no AVX-512), Internet OFF
- 모델 + wheels는 Kaggle Dataset에 미리 업로드 → 오프라인 로드
- 채점: **Code competition** (kernel 실행해서 submission.csv 생성, 시간 측정 포함)

### 채점 규칙 (TA가 강화한 룰)
```
Score = max(0, Macro_F1 × 100 − max(0, (T − 1) × 2.5))

  T = 추론 루프 시간 (초, 180장 전체)
  1초 미만: 페널티 0
  1초 초과: 1초당 2.5pt 감점
  30초 이상: DQ
  Macro-F1은 6 클래스 평균
```

100점에 도달하려면 F1=1.0 AND T≤1s, 또는 그 근방. 현실적으론 F1 0.98 + T 1.4s → 97.5점.

### 환경 변수
- Kaggle CPU 시간 변동성 매우 큼 (commit lottery): 같은 모델이 1.38s ~ 3.18s 변동
- ONNX Runtime CPU EP가 가장 빠름 (OpenVINO는 AVX-512 부재로 느림)
- 일일 5회 제출 한도

---

## 2. 학습 자산 & 검증된 사실

### Teacher
- ConvNeXt-Tiny @ input 224, val F1 = 100.00
- 40 epoch, EMA 0.999, AdamW LR=1e-4 + 5ep warmup + cosine
- 111MB, hidden F1 미측정 (KD용으로만 사용)

### Augmentation recipe (검증됨)
```python
RandomMotionBlur(p=0.6, kernel_sizes=(7,11,15,19,23))  # 핵심!
RandomRotation(15°)
RandomHorizontalFlip + RandomVerticalFlip
ColorJitter(brightness=0.4, contrast=0.2)
```
- 이 recipe = "aug_neudet_paper" (NEU-DET 논문에서 사용한 조합)
- Motion blur 없으면 stress robustness 80% 손해 (실측)
- 강한 aug (Mixup + 강 ColorJitter + Affine 다 합침)는 -9.5pt 손해 (실측)

### KD 설정
- α = 0.3 (hard CE) / 0.7 (KL soft)
- T = 4.0
- mixed-input (teacher 224, student 128 동시 forward)
- label_smoothing 0.1

---

## 3. Submission 이력 (실제 leaderboard 점수)

| ver | model | input | aug | KD | T (kaggle) | Score | hidden F1 |
|---|---|---|---|---|---|---|---|
| v1 | FastViT-T12 | 192 | original | X | 0.82s* | 89.53 | — |
| v9 | FastViT-T12 | 192 | strong | X | 4.80s | 81.61 | — |
| v10 | FastViT-T12 | 192 | original | X | 5.45s | 86.06 | — |
| v11 | T12 + SA12 ensemble | 192 | original | X | 12.22s | 64.70 | — |
| v12 | FastViT-T12 | 128 | original | X | 2.11s | 90.06 | — |
| v15 | FastViT-T12 | 128 | original | ResNet50 | 2.39s | 90.36 | 0.9384 |
| v20 | FastViT-T12 | 128 | original | ConvNeXt-T | 2.13s | 91.11 | 0.9392 |
| v25 | FastViT-T12 | 128 | **aug_neudet** | ConvNeXt-T | 2.42s | 93.68 | **0.9723** |
| v26 | FastViT-T8d | 128 | aug_neudet | ConvNeXt-T | 1.38s | **94.59** | 0.9554 |
| v31 | FastViT-SA12 | 96 | aug_neudet | ConvNeXt-T | 2.10s | 91.73 | 0.9448 |

*v1은 local CSV 시간 (이후 룰 변경으로 notebook submission 강제됨)

### Hidden F1 역산 패턴
- **T12 backbone + 128 input + aug_neudet + ConvNeXt-T KD** = 0.9723 (현 최고)
- T8d (작은 backbone) = 0.9554 (-1.7)
- SA12 + 96 input = 0.9448 (-2.8) — backbone 키워도 input 줄이면 손해

---

## 4. 시도해본 것 & 결과

### (a) Backbone 다양화 (5종, 같은 recipe로 학습)
| backbone | input | val | local sec/180 | kaggle est |
|---|---|---|---|---|
| FastViT-SA12 | 128 | 100 | 0.338s | 2.25s |
| FastViT-SA12 | 96 | 100 | 0.171s | 1.14s |
| FastViT-T12 | 128 | 100 | 0.317s | 2.11s |
| FastViT-T12 | 96 | 100 | 0.302s | 2.02s |
| FastViT-T8d | 128 | — | 0.207s | 1.38s |
| EfficientFormerV2-S1 @128 | FAILED | — | — | — |
| EfficientFormerV2-S0 @128 | FAILED | — | — | — |
| MobileNetV4-Conv-Medium @128 | 99.44 | 0.094s | 0.63s | — |

EfficientFormerV2는 224 input에 고정된 reshape (`shape '[B, 8, -1, 49]'`) 때문에 128 안 됨.

### (b) Augmentation grid (12+ 실험)
- blur 없는 recipe: 모두 stress 70-78 (망)
- blur 포함: 모두 stress 98+ (OK)
- 강한 aug 합치기: 손해 (v9 -9.5pt 실측)
- NEU-DET 논문 recipe (rotation 15° + brightness 0.4 추가): +3.3pt 실측 ⭐
- TrivialAugmentWide, RandAugment m5/m9, RGB channel shuffle 등 다 시도 — aug_neudet과 비슷하거나 손해

### (c) HP grid (KD α × T × LR)
- 27 configs 중 6 완료 후 중단 (marginal gain, time-bound)
- 최고: lr=5e-4, α=0.3, T=4 → stress 98.93 (현재 default)

### (d) Linear Probe / LoRA — 코드 버그로 무효
- freeze_backbone 매칭 잘못해서 90%+ trainable 됨 (사실상 full finetune)

### (e) Hidden 예측 proxy 시도 (모두 실패)
1. **Val F1**: 모든 좋은 모델이 100 → saturated, 변별 불가
2. **K-fold CV**: T12_128 5-fold 모두 100/100 → CV도 saturated
3. **Stress eval** (motion blur 23 + noise + jpeg30 + brightness): hidden F1과 **음의 상관** (Spearman ρ = -0.40)
   - v20: hard stress F1 76.29 / hidden 0.9392
   - v25: hard stress F1 72.47 / hidden 0.9723 ← stress 낮은데 hidden 최강
   - 결론: 합성 stress는 hidden 분포가 아닌 다른 것을 측정 중
4. **TTA (HFlip+VFlip+HV-flip avg)**: stress level에 따라 -1.5 ~ +4 변동, 일관성 없음

**현재 결론: 로컬에서 hidden F1을 정량 측정할 방법이 없음.**

---

## 5. 현재 학습 중 (model soup)

기대치: hidden F1을 추가 inference 비용 없이 push.

```python
seeds = [0, 1, 2, 42, 100]
for backbone in ['fastvit_t12 @ 128', 'fastvit_t8d @ 128']:
    states = [train(seed) for seed in seeds]   # 같은 recipe, 다른 seed
    soup = mean(states)                          # weight averaging
    export(soup)  # 단일 모델, inference 시간 동일
```
- 메커니즘: Wortsman et al. 2022 (Model Soups) — flat minimum 근처 평균이 hidden 일반화 ↑
- 기대 lift: +0.5 ~ +1.5 hidden F1
- 비용: 학습만 ~15분, 제출 0회

---

## 6. 이미 검토하고 폐기한 옵션

- **TTA on submission**: stress eval에서 일관성 없음 (-1.5 ~ +4), 시간 3-4x 폭증 → 페널티 +7-10pt
- **Multi-model ensemble**: 시간 합산 → 페널티 손해 (v11 ensemble 64.70 실측)
- **OpenVINO**: Kaggle CPU AVX-512 없어서 plain CPU EP보다 느림
- **CSV 제출 (local 시간)**: 룰상 notebook 강제

---

## 7. 풀려는 핵심 질문

1. **F1 천장 0.9723을 더 올릴 수 있는 검증된 기법은?**
   - 현재 시도 중: model soup
   - 떠오르는 추가 옵션:
     - **Stronger teacher** (ConvNeXt-Base/Swin-B로 교체 후 재 KD)
     - **Multi-teacher KD** (ConvNeXt-T + Swin-T + EFv2-S 동시)
     - **Pseudo-labeling** on test images (semi-supervised)
     - **Self-distillation / Born-again** (v25를 새 teacher로)
     - **MixUp 약하게** (α=0.05~0.1) — 강한 건 손해 확인됨
     - **CutMix** (시도 안 함)
     - **Stochastic Weight Averaging (SWA)** — soup의 시간축 버전
     - **자기지도 사전학습** (DINO/MAE on competition data)
     - **Class-balanced focal loss** — confusion matrix 분석 후 hard class 가중치

2. **시간 (T)을 더 줄일 방법은?**
   - INT8 양자화 (onnxruntime quantization toolkit) → 시간 ~50% 감소 가능, F1 ~0.5-1pt 손해 가능
   - INT16 양자화
   - Reparameterization (FastViT는 이미 적용됨)
   - Pruning (structured) — speed gain 작음, 위험
   - 더 작은 input — 96 미만은 정보 손실 큼
   - 더 작은 backbone — T8d보다 작은 건 F1 손해 큼

3. **Hidden generalization을 측정할 새로운 proxy는?**
   - 합성 stress는 실패
   - 가능성:
     - **Class confusion structure** 비교 (model A vs B의 confusion matrix 차이)
     - **Calibration error** (ECE) — 잘 calibrated된 모델이 hidden 더 좋을지
     - **Prediction agreement between seeds** — seed 간 예측 분산이 작으면 robust
     - **Adversarial robustness** (FGSM ε=0.01)

4. **NEU-DET / 강철 표면 결함 도메인 특화 기법은?**
   - 텍스처 분류는 ConvNet inductive bias가 ViT보다 유리 — ConvNeXt 계열로 student 옮길 가치 있나?
   - Wavelet/Gabor feature integration (전통 기법)
   - Industrial defect SOTA 논문 (2023-2026) 중 NEU-DET 채택한 것? 어떤 backbone + recipe?

5. **추가 데이터 활용?**
   - 원본 NEU-DET (1800장) 전체 사용 가능한지 확인 필요
   - 다른 강철 결함 dataset (Severstal Steel Defect, GC10-DET) 으로 사전학습 가치?

---

## 8. 제약사항

- ML only (수동 라벨링 X, 공정 경쟁)
- 학습 시간 무관, 안정적 성능 우선
- 오늘 남은 제출: ~3회 (이미 SA12_96 실패 1회 사용)
- GPU: RTX 5080 로컬 (학습 빠름)

---

## 요청

위 정황 기반으로, **검증된 메커니즘이 있는 기법** 중 우리가 안 시도한 것 또는 잘못 시도한 것을 짚어줘. 우선순위 + 기대 lift + 리스크 명시. 특히:

1. soup 외에 hidden F1을 +0.5~2pt 올릴 가장 가능성 높은 path
2. 시간 (T)을 1초 미만으로 끌어내릴 quantization 전략 (어떤 calibration이 권장되는지)
3. NEU-DET / steel defect 도메인의 최근 SOTA recipe
4. Hidden generalization을 측정할 새로운 proxy (val saturated, synthetic stress 실패한 상태에서)

각 제안에 메커니즘 근거와 시도해야 하는 우선순위를 명시해줘.
