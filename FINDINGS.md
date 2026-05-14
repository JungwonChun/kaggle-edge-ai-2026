# NEU-DET Edge AI Challenge — 모델 & Augmentation 종합 정리

**작성일**: 2026-05-15
**상태**: 진행 중. 현 leaderboard best = v26 (94.59)

---

## 1. 대회 룰 & 환경

### 채점 공식 (TA 강화 룰)
```
Score = max(0, Macro_F1 × 100 − max(0, (T − 1) × 2.5))

  T = 추론 루프 시간 (초, 180장 전체)
  1초 미만: 페널티 0
  1초 초과: 1초당 2.5pt 감점
  30초 이상: DQ
  Macro-F1 = 6 클래스 F1의 평균
```

### Kaggle 실행 환경
- **CPU only** (AMD EPYC 7B12, AVX2 있음, AVX-512 없음)
- **Internet OFF** (model + wheels 사전 dataset 업로드)
- **Code competition** (kernel commit → 시간 측정 → Submit to Competition)
- **5 submissions/day**
- **Submit kernel = bench kernel × ~4.2x overhead** (2026-05-15 측정)
  - v25: bench 0.86s → submit 3.57s
  - mnv3_large: bench 0.37s → submit 1.55s

### 데이터
- Train: 1440장 (240/class × 6 class)
- Validation (open): 180장 (30/class) — 거의 모든 좋은 모델이 100 달성 → saturated
- Hidden test: 180장, Kaggle 내부에서만 접근

---

## 2. 검증된 Augmentation Recipe — `aug_neudet`

### 최적 조합 (실측 검증)
```python
transforms.Compose([
    RandomMotionBlur(p=0.6, kernel_sizes=(7,11,15,19,23)),   # ⭐ 필수
    transforms.RandomRotation(15),                            # +0.5~1pt
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.2),     # +0.5~1pt
])
```

### Augmentation 실험 결과 정량 비교 (15+ 실험)

| recipe | stress robust | hidden 추정 | 비고 |
|---|---|---|---|
| **aug_neudet (현 best)** | 98+ | 0.97 ⭐ | rotation + brightness 추가 |
| aug_blur_only | 98+ | 0.94 | base |
| aug_current (blur + erase) | 98+ | 0.94 | baseline |
| aug_zero (no aug) | 78 | ~0.90 | 망 |
| aug_hflip (flip only) | 76 | ~0.86 | blur 없음 → 망 |
| aug_flip2 (2 flip) | 70 | ~0.83 | blur 없음 → 망 |
| aug_blur_randaug_m9 | 98 | 0.95 | FastViT default 비슷 |
| aug_neudet_rgb | 98 | 0.94 | RGB shuffle |
| aug_combined (왕창) | 92 | 0.88 | 강한 aug → 손해 |
| v9 strong aug | — | 0.84 | Mixup+CutMix+Affine 망 (실제 -9.5pt 측정) |

### 핵심 발견 (실측)
1. **Motion blur 필수** — 없으면 stress robustness 80% 손해 (70-78 vs 98+). 압도적으로 큰 leverage.
2. **rotation 15° + brightness 0.4 = aug_neudet_paper 핵심** — blur만 있는 baseline 대비 hidden F1 **+0.034** (0.939 → 0.973, v20→v25 실측)
3. **강한 aug는 손해** — Mixup + 강 ColorJitter + RandomAffine 합치면 -9.5pt (v9 실측)
4. **RandAugment / TrivialAugment 무의미** — aug_neudet과 비슷하거나 약간 손해

### 미시도 (potential 큰 leverage)
- **RandomResizedCrop(scale=(0.8, 1.0))** — 현재 pipeline에 crop 없음! 표준 ImageNet recipe 누락
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** — 산업 결함 검사 표준 전처리
- **Mild MixUp (α=0.05)** — 강한 건 망했으나 mild 미시도
- **AugMix** — consistency regularizer (Hendrycks 2019)
- **Gamma correction** — 조명 변동 simulator

---

## 3. Knowledge Distillation 셋업

### Teacher
- **ConvNeXt-Tiny @ input 224**
- 40 epoch, EMA decay 0.999, AdamW LR=1e-4 + 5ep warmup + cosine
- val F1 = **100.00** (saturated)
- 111MB (mega_kd/teacher_convnext.pth)

### KD 하이퍼파라미터 (validated)
```python
KD_ALPHA = 0.3    # hard CE weight (1-α = 0.7 = soft KL weight)
KD_T     = 4.0    # softmax temperature
LABEL_SMOOTHING = 0.1
```

### Mixed-input architecture
- Teacher: 224×224 input
- Student: 128×128 (or 96×96 for smaller)
- 두 해상도 동시 forward → soft target은 teacher가 224에서 생성
- 같은 augmentation 적용 (PIL 변환 후 두 size로 normalize)

### HP grid search
- LR × α × T = 27 configs grid 일부 시도
- 최고: lr=5e-4, α=0.3, T=4 (현재 default)
- α=0.5, T=8 등 시도했으나 marginal

---

## 4. 모델 선택 — Architecture 비교

### 4.1 학습한 모델 전체 (val F1 + Kaggle 시간)

#### 기존 자산 (이전 학습 + 제출 이력 있음)
| 모델 | params | input | val | Kaggle T | hidden F1 | score | 비고 |
|---|---|---|---|---|---|---|---|
| **v20** T12_128 mega-KD | 6.5M | 128 | 100 | 2.13s | 0.9392 | 91.11 | mega-KD baseline |
| **v25** T12_128 aug_neudet | 6.5M | 128 | 100 | 2.42s | **0.9723** ⭐ | 93.68 | hidden F1 최강 |
| **v26** T8d_128 aug_neudet | 6.5M | 128 | — | **1.38s** | 0.9554 | **94.59** ⭐ | leaderboard best (시간 운) |
| **v30** T12_96 aug_neudet | 6.5M | 96 | 100 | ~2.02s | — | — | 미제출 |
| **v31** SA12_96 aug_neudet | 10.6M | 96 | 100 | 2.10s | 0.9448 | 91.73 | input 줄여서 시간↓ 시도 |
| SA12_128 | 10.6M | 128 | 100 | ~2.25s | — | — | 미제출 |
| MNv4_med_128 | 8.4M | 128 | 99.44 | ~0.63s (local) | — | — | 미제출 |
| **v36** MNv3-Large_128 | 4.2M | 128 | 100 | **1.55s** | **0.9343** | **92.05** | 2026-05-15 제출 |

#### Grid Search 결과 (10개 architecture × 3 LR = 30 runs, 2026-05-15)
모두 aug_neudet + ConvNeXt-T KD 통일 (recipe fixed, architecture만 변경)

| 모델 | params | best LR | val F1 | local T | Kaggle bench |
|---|---|---|---|---|---|
| **mnv3_large_128** ⚡ | 4.2M | 1e-3 | 100 | 0.063s | **0.367s** |
| **effnet_b0_128** | 4.0M | 1e-3 | 100 | 0.203s | 0.767s |
| **convnextv2_atto_128** | 3.4M | 3e-5 | 100 | 0.230s | 1.165s |
| **edgenext_s_128** | 5.3M | 1e-4 | 100 | 0.267s | 1.531s |
| convnextv2_femto_128 | 4.85M | 3e-5 | 100 | 0.291s | (미측정) |
| resnet50_128 | 23.5M | 1e-4 | 100 | 0.417s | (미측정) |
| effnetv2_s_128 | 20.2M | 1e-3 | 100 | 0.488s | (미측정) |
| mobilevitv2_128 | 4.4M | 3e-4 | 100 | 0.492s | (미측정) |
| tinyvit_5m_128 | 5.07M | 1e-4 | 100 | 0.596s | (미측정) |
| convnextv2_nano_128 | 15.0M | 3e-5 | 100 | 0.690s | (미측정) |

### 4.2 LR Grid 발견
- **ConvNeXt-V2 family**: LR=1e-3 폭락, **LR=3e-5 ~ 1e-4** 필요 (LayerNorm 기반, 작은 LR로 안정)
- **EfficientNet / MobileNet (BN 기반)**: LR=1e-3 작동, robust
- **ViT-based (TinyViT, MobileViT)**: LR=1e-4 ~ 3e-4 최적

### 4.3 Hidden F1 측정된 architecture 패턴

```
v25 T12_128 (FastViT)     : 0.9723
v26 T8d_128 (FastViT)     : 0.9554  (-0.017 vs T12)
v31 SA12_96 (FastViT)     : 0.9448  (-0.028, input 96 손해)
v20 T12_128 (다른 recipe) : 0.9392  (aug_neudet 누락 -0.034)
v36 MNv3-Large (MobileNet): 0.9343  (-0.038, 다른 family)
```

**관찰**:
- 같은 backbone family + same aug_neudet → F1 0.94 ~ 0.97 (입력 크기 영향)
- **다른 family (MobileNet)는 hidden F1 천장 낮음** — 0.93. NEU-DET literature에서 MNv3가 평균 96% 정도 보고되지만 우리 셋업은 1440 train + KD에서 0.93 머무름
- **input 128 > 96** for hidden F1 (v25 vs v30 비교 시 +0.03)

---

## 5. Hidden F1 간접 측정 시도 (Val Saturated 우회)

### 시도한 proxy 종합 (논문 검증 기법)

| Proxy | 메커니즘 | 우리 데이터 결과 | 결론 |
|---|---|---|---|
| **K-fold CV val** | 5 fold OOF | 모두 100/100 | **무용** (saturated) |
| **Stress eval F1** (motion blur + noise + jpeg) | 합성 perturbation 강건성 | Spearman ρ = **-0.40** | **음의 상관** — 사용 금지 |
| **TTA delta** (HFlip+VFlip avg) | view invariance | per-fold -0.07, fold 1만 -0.35 | 효과 없음 / 불안정 |
| **Confidence margin** (top1-top2 softmax) | 의사결정 boundary distance | ρ = **-1.00** (N=4) | **counter-intuitive: 낮은 margin = 높은 hidden** |
| **Expected Calibration Error** | confidence vs accuracy 일치 | ρ = +1.00 (N=4) | 동일 패턴 (miscalibrated = 좋음) |
| **Silhouette score** (feature space) | class cluster cohesion | ρ = -0.50 (N=3) | 약한 신호 |
| **kNN F1** (penultimate features) | feature separability | 거의 다 100 saturated | 무용 |
| **Linear Probe** (train→val features) | feature quality | 거의 다 100 saturated | 무용 |
| **Born-Again uncertainty** | seed 간 disagreement | (미시도) | — |

### 핵심 발견
1. **모든 proxy가 small N (3-4 known hidden) 으로 검증 불가** — 통계적 power 부족
2. **합성 stress eval은 NEGATIVE 상관** — hidden distribution이 motion blur류 perturbation과 다르다
3. **Counter-intuitive 패턴**: val에서 under-confident (margin 낮음, miscalibrated) 모델이 hidden 잘함. 메커니즘: val 100 도달한 모델 중 confidence가 낮은 건 적절한 uncertainty 유지 → 일반화 강함
4. **로컬에서 hidden F1을 정량 예측할 방법 없음** — submission 검증이 유일

### Model Soup 시도 (4 variant, 모두 실패)
| Variant | 메커니즘 | 결과 |
|---|---|---|
| v1: raw avg | 직접 weight 평균 | val 34 (FastViT multi-branch raw weights 충돌) |
| v2: EMA-only avg | 시점 일관성 | val 66 (EMA 40 epoch에선 underfit) |
| v3: reparam-then-avg | inference 구조에서 평균 | val 38 (BN stats 호환 안 됨) |
| v4: SWA-style BN recal | BN running stats 재계산 | val 96 (recovery했으나 individual mean 99.5 못 넘음) |

**결론**: FastViT + small dataset 조합에 Model Soup 적용 불가. ViT/CLIP은 LayerNorm이고 dataset 큼.

### INT8 양자화 시도 (3 variant, 모두 실패)
| Variant | 시간 변화 | val F1 변화 |
|---|---|---|
| dynamic INT8 | +2.9s (3x 느려짐!) | -71pt (28%) |
| static INT8 (QInt8) | +0.9s | -33pt (67%) |
| static QUInt8 | +0.47s | -38pt (62%) |

**결론**: FastViT custom op들이 ORT CPU EP INT8에서 효율 fallback 발생. 양자화 dead end.

---

## 6. Kaggle CPU 부하 측정

### 2026-05-15 측정 (Submit kernel vs Bench kernel)
같은 ONNX, 같은 inference loop, 다른 kernel 구조:

| 모델 | Bench kernel | Submit kernel | 비율 |
|---|---|---|---|
| v25 T12_128 | 0.86s | 3.57s | 4.15x |
| mnv3_large | 0.37s | 1.55s | 4.19x |

**관찰**: Submit kernel은 bench kernel 대비 **약 4.2x 느림**.
- 추정 원인: pip install + diagnostic dump + ensemble path search 등 overhead, 또는 다른 시간대 CPU 부하

### 영향
- v25 (F1 0.9723) 오늘 재제출 시 T~3.6s → 페널티 6.4 → **score 90.79** (현 leaderboard 94.59보다 나쁨)
- 작은 모델 (mnv3 bench 0.37) → submit ~1.55s → 페널티 1.4 OK
- 중간 모델 (effnet_b0 bench 0.77) → submit ~3.2s → 페널티 5.5 위험
- 큰 모델 (convnextv2_atto bench 1.17) → submit ~4.9s → 페널티 9.7 매우 위험

### Lottery / Variance
- Kaggle CPU는 시간대별 / 호스트별 variance 큼
- 어제 (2026-05-13) v25 lottery 3회: 2.73 / 2.76 / 3.39s
- 오늘 (2026-05-15) v25 1회: 3.57s
- → **시간대별 차이 1-2초 가능**

---

## 7. 현재 상황 (2026-05-15)

### Leaderboard
```
1. 8           100.00
2. team5       100.00
3. Team 2       99.92
4. 강병오 외       99.72
...
9-10. ‍jungwonchun  94.59  ← 우리 (v26 T8d_128)
```

### 오늘 사용한 submission
- v31 SA12_96: 91.73 (2026-05-14 KST)
- **v36 mnv3_large**: 92.05 (2026-05-15 KST, 오늘)

### 측정된 hidden F1 (확정 5개)
```
v25 T12_128 aug_neudet : 0.9723  ⭐ best F1
v26 T8d_128 aug_neudet : 0.9554
v31 SA12_96            : 0.9448
v20 T12_128 mega-KD    : 0.9392
v36 mnv3_large_128     : 0.9343  (오늘 측정)
```

### Architecture별 추정 hidden F1 (priors)
| 모델 | Kaggle bench T | 추정 hidden F1 | 추정 score (submit T 4.2x) |
|---|---|---|---|
| effnet_b0 | 0.767s | 0.95~0.97 (literature) | 91~93 |
| convnextv2_femto | ~1.2s | 0.96~0.98 (texture 강) | 86~89 |
| convnextv2_atto | 1.165s | 0.94~0.96 | 85~87 |
| edgenext_s | 1.531s | 0.95~0.96 | 82~83 |
| resnet50 | ~1.5s | 0.97~0.99 (NEU-DET classic) | 84~86 |

**현실**: 오늘 submit kernel 환경에선 **새 모델로 v26 (94.59) 넘기 어려움**. v25는 F1 ceiling 좋지만 시간 손해.

---

## 8. 미개척 Leverage (다음 단계)

### A. Data work (가장 큰 untapped leverage)
1. **RandomResizedCrop 추가** → v25 recipe 재학습
   - 메커니즘: view invariance
   - 기대 lift: +0.5~1.5pt
2. **CLAHE preprocessing** — 산업 결함 표준
   - 기대 lift: +0.2~0.5pt
3. **외부 NEU-DET 1800장** (Song & Yan 2013, 공개)
   - 우리 1440 train + 추가 ~360장
   - 기대 lift: +0.5~1.5pt
4. **Mild MixUp (α=0.05)**
   - 기대 lift: +0.2~0.5pt

→ A+B+C+D 결합 시 hidden F1 0.97 → **0.98~0.99 가능**

### B. Architecture 추가 검증 (1-2 submission)
- **effnet_b0** 또는 **convnextv2_femto** 1회 제출로 ceiling 확인
- 단 오늘 submit kernel 부하 무거우면 보류

### C. Ensemble Distillation (Plan A)
- ConvNeXt-T + Swin-T + EFv2-S 3 teacher → 단일 student KD
- inference 시 단일 forward (시간 페널티 0)
- 기대 lift: +0.5~1.5pt

### D. Born-Again (v25 self-distill)
- v25를 teacher로 새 T12 student
- 기대 lift: +0.3~0.8pt

---

## 9. TA 조언 반영 정리

### 받은 조언 (이규성 조교)
> "Quantity 뿐 아니라 Quality, Diversity, Test Distribution Alignment를 함께 고려"
> "t-SNE나 UMAP과 같은 visualization 기법, Linear Probing"
> "Linear Probe → LoRA / Partial Finetuning → Full Finetuning → Scratch 점진적"
> "augmentation이 test distribution과 얼마나 잘 정렬되어 있는지가 중요"

### 우리 실행 상황
| TA 조언 | 우리 실행 | 결과 |
|---|---|---|
| Data quality/diversity | aug_neudet recipe 검증, 외부 NEU-DET 미사용 | 50% 완료 |
| Test distribution alignment | motion blur가 strong signal 확인 | 핵심 통찰 |
| t-SNE / UMAP | 미실행 | TODO |
| Linear Probing | 실행 (saturated → 무용) | 부분 |
| LP → LoRA → Full | LP / LoRA 코드 버그로 무효 | TODO |
| 점진적 fine-tuning | full finetune 위주 | 단편적 |

---

## 10. 핵심 차트 — 모델 선택의 trade-off

```
Hidden F1 ↑
    0.99 |
    0.98 |  (target zone)
    0.97 | ★ v25 T12_128                      ConvNeXtV2-Nano (추정)
    0.96 |                                    effnet_b0 (추정?)
    0.95 |                v26 T8d_128         convnextv2_atto (추정?)
    0.94 |                v31 SA12_96
    0.93 |  v20 mega-KD                       mnv3_large
    0.92 |
         └────────────────────────────────────────────────────────→ Kaggle T (s)
              0.5      1.0      1.5      2.0      2.5      3.0      3.5

  Time penalty:   0     0       1.25     2.5      3.75     5.0     6.25
```

**최적 = (F1 0.97+, T < 1.5s) zone**. 우리 portfolio엔 아직 없음.

---

## 11. 다음 actionable plan

### 단기 (오늘~내일)
1. **데이터 작업** (model 더 늘리기보다)
   - RandomResizedCrop 추가 v25 재학습
   - CLAHE preprocessing 적용
   - 외부 NEU-DET 1800장 다운로드 + 통합
2. **남은 submission 보존** — 오늘 CPU 부하 환경에서 추가 도박 무의미

### 중기 (이번 주)
3. **Ensemble distillation** (Plan A)
   - ConvNeXt-T + 새 ConvNeXt-V2-Nano teacher + EfficientNet-V2-S teacher
   - 평균 soft target → 단일 student (T12_128) KD
4. **Born-Again**
5. 가벼운 CPU 시간대 lottery (오전 KST)

### 검증 못 한 가설 (TODO)
- Pseudo-labeling on hidden test (test 이미지 로컬 미접근, Kaggle 라운드트립 필요)
- DINOv2 feature finetune
- YOLOv8-cls
- Multi-scale 학습

---

## 12. 핵심 결론 한 줄

> **v26 (T8d_128 + aug_neudet) = 현 best (94.59)**.
> v25는 F1 천장 0.97이지만 시간 손해, **새 architecture는 모두 hidden F1 천장 낮거나 시간 페널티 큼**.
> 진짜 leverage = **데이터 보강 (RandomResizedCrop + 외부 데이터) + v25 recipe 재학습** → 0.98+ F1 노림.
