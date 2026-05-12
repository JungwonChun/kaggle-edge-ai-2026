# 진행 상황 + 그리드 서치 분석 (2026-05-12)

## 1. 현재 리더보드 위치

```
1. 8           100.00
2. team5       100.00
3. Team 2       99.92
4. 강병오 외       99.72
5. 7            99.44
6. 강철           99.44
7. 9조           98.35
8. 6            97.77
9. team4        92.24
10. ‍jungwonchun  91.11  ← 우리 (rank 10)
11. 강병오 외       84.98
12. Baseline    46.13
```

**우리 best 91.11** = v20 mega-KD (ConvNeXt-Tiny@224 teacher, FastViT-T12@128 student, multi-seed best=42, plain ORT, Kaggle 2.13s).

## 2. 우리 제출 history (Total: 8 successful submissions)

| 버전 | 모델 | 환경 | Kaggle 시간 | 점수 | 비고 |
|---|---|---|---|---|---|
| v1 | FastViT-T12_192 원본 aug | CSV upload | 0.82s(local) | **89.53** | 첫 성공 |
| v8 | placeholder | — | — | 4.76 | 진단용 |
| v9 | FastViT-T12_192 STRONG aug | Notebook | 4.80s | 81.61 | aug 너무 강함 → 손해 |
| v10 | FastViT-T12_192 원본 aug 재학습 | Notebook | 5.45s | 86.05 | 정직한 측정 |
| v11 | 앙상블 (sa12+t12+t12) | Notebook | 12.22s | 64.70 | 시간 페널티로 망 |
| v12 | FastViT-T12_128 (input ↓) | Notebook | 2.11s | **90.06** | 시간 최적화 |
| v15 | + ResNet50 KD | Notebook | 2.39s | **90.36** | KD 추가 |
| v20 | mega-KD (ConvNeXt teacher + multi-seed) | Notebook | 2.13s | **91.11** ⭐ | 현 best |

## 3. F1 역산 (TA 룰 기준)

```
공식: Score = max(0, F1×100 - max(0, (T-1) × 2.5))

v12 (90.06, T=2.11): F1 = 0.9285
v15 (90.36, T=2.39): F1 = 0.9384
v20 (91.11, T=2.13): F1 = 0.9392
```

→ KD 도입으로 F1 0.93→0.94 (+1pt), mega-KD로 +0.1pt 추가. **F1 천장 ~0.94**가 우리 architecture 한계로 보임.

## 4. 학습 자산

### Teacher 모델 (mega_kd/teacher_convnext.pth)
- ConvNeXt-Tiny @ input=224
- 40 epoch, EMA decay 0.999, LR=1e-4 + warmup, AdamW
- val Macro-F1 = 100.00
- 111MB

### Student 모델 (mega_kd/best_student.onnx = student_seed42)
- FastViT-T12 @ input=128
- ConvNeXt-Tiny teacher로 mixed-input KD (teacher 224, student 128 동시 forward)
- KD: α=0.3, T=4, label_smoothing=0.1
- 60 epoch with EMA
- 4 seed [0,1,2,42] 학습 후 stress eval로 best 선택 (seed=42)
- val Macro-F1 = 100, stress_avg = 98.66
- 26MB

### Kaggle Dataset (jungwonchun/fastvit-t12-neu-det v10)
- best_student_kd_convnext.onnx (위 mega-KD best)
- wheels/ (plain onnxruntime 1.26 + 의존성)

### Kaggle Kernel (jungwonchun/fastvit-t12-edge-ai-submit v20)
- 자동 ONNX 발견, CPU EP forced, threads=4, batch=32
- 대회 데이터 test/test/images/ 자동 검색 (180장)

## 5. 진행 중인 실험들

### (a) TA-guided 실험 grid (`ta_experiments/`)

Phase 1: Augmentation ablation + Capacity 전략 (12개)
Phase 2: NEU-DET 논문 + FastViT 공식 recipe (6개)

**현재 상황 (12/12 진행 중 → phase 2 6개 대기)**:

| # | name | strategy | trainable | val | **stress_avg** | blur23 | 비고 |
|---|------|----------|-----------|-----|----------------|--------|------|
| 1 | aug_zero | full | 100% | 100 | **78.74** | 낮음 | aug 없음 |
| 2 | aug_hflip | full | 100% | 100 | **76.70** | 낮음 | flip만 |
| 3 | aug_flip2 | full | 100% | 100 | **70.81** | 낮음 | flip 2개 |
| 4 | aug_flip_color | full | 100% | 100 | **75.57** | 낮음 | flip+color (blur X) |
| 5 | aug_current_no_erase | full | 100% | 100 | **98.81** | 높음 | blur 포함! |
| 6 | aug_blur_only | full | 100% | 100 | **98.59** | 높음 | blur+flip만 |
| 7 | linear_probe | linear (BUG) | 90.3% | 99.44 | 90.10 | — | 코드 버그로 90% trainable |
| 8 | partial_finetune | partial | 96.2% | 100 | 91.48 | — | last stage만 |
| 9 | lora_r8 | lora (BUG) | 100% | 100 | **98.89** | 높음 | LoRA freeze 안 됨, 결과는 best |
| 10 | lp_aug_flip2 | linear (BUG) | 90.3% | 100 | **56.54** | 낮음 | blur 없는 partial → 망 |
| 11 | partial_flip2 | partial | 96.2% | 100 | **72.48** | — | blur 없는 partial → 망 |
| 12 | lora_flip2 | lora (BUG) | 진행 중 | | | | |

**대기 중 (Phase 2, 6개)**:
- aug_blur_randaug_m5: blur + RandAugment magnitude 5
- aug_blur_randaug_m9: blur + RandAugment magnitude 9 (FastViT default)
- aug_neudet_paper: NEU-DET 논문 정확 재현 (blur + rotation 15° + brightness 0.4)
- aug_neudet_rgb: NEU-DET + RGB channel shuffle
- aug_neudet_trivial: blur + TrivialAugmentWide
- aug_combined: 모두 결합

### (b) HP grid (중단됨)
- LR × KD_ALPHA × KD_T = 27 configs
- 6/27 완료 후 중단 (TA-guided로 전환)
- 최고: lr=5e-4, α=0.3, T=4 → stress 98.93

## 6. 결정적 분석 — Augmentation 인사이트

### Motion blur가 stress robustness의 80%

```
no blur (1~4번): stress 70-78  ← 모두 망
blur 포함 (5,6,9): stress 98-99 ← 모두 OK

→ 다른 aug (flip, color, erasing)는 미미한 기여
→ blur 하나가 perturbation robustness 거의 다 결정
```

### "왕창 aug" 가설 검증 (v9 실측)

```
v9: blur + GaussianNoise + RandomAffine + 강한 ColorJitter + Mixup + CutMix
    → hidden 81.61 (우리 weak aug 91.11보다 -9.5pt 손해)
    
결론: aug 양보다 종류/강도 매칭이 중요. "왕창"은 손해.
```

### Linear Probe / LoRA 코드 버그

내가 짠 `freeze_backbone`/`apply_lora`가 FastViT 구조에서 제대로 freeze 안 함:
- `'head' in name` 매칭이 너무 광범위
- LoRA insertion이 timm 구조와 안 맞음

결과: "Linear Probe"가 90% trainable, "LoRA"가 100% trainable로 사실상 full finetune. 진짜 LP/LoRA 효과 검증 못 함.

→ 진짜 LP/LoRA가 도움 될지는 미해결. 별도 fix 필요시 가능.

## 7. 핵심 발견 요약

1. **Motion blur는 hidden test 대응에 필수** (없으면 stress 70-80, 있으면 98+)
2. **다른 aug (flip/color/erasing)는 부차적** — 단독으로는 효과 없음
3. **강한 aug는 손해** (v9 실측 -9.5pt) — sweet spot에서 멀어지면 양쪽 다 손해
4. **F1 천장 ~0.94** 우리 architecture에서. stress 98이어도 hidden 91 한계
5. **stress eval과 hidden 약한 상관**: stress 98+ 모델들 모두 hidden 90-91. 더 미세한 구별은 hidden 직접 측정 필요

## 8. 다음 단계 계획

### 즉시 (Phase 1+2 완료 후 ~15분 뒤)
1. **모든 18개 실험 결과 stress_avg 정렬**
2. **best ONNX 자동 export**
3. **Kaggle Dataset/Kernel push (자동)**
4. **사용자 OK 받고 제출** (1회 차감)

### 그 후 (제출 결과에 따라)
**시나리오 A (92+ 도달)**: stress eval 신뢰 가능 → 더 정교한 aug grid
**시나리오 B (91 천장)**: TTA 또는 backbone 교체
**시나리오 C (<90)**: 평가 전략 재설계 (CV)

### 시도해볼만한 추가 레버
- **TTA (Test-Time Augmentation)**: HFlip만 평균 → +1~2pt 가능
- **Multi-seed ensemble** (시간 페널티 신경 쓸 정도 짧으면)
- **FastViT-SA12** (distill version) 같은 더 강한 backbone
- **Born Again Network** (현 best student를 teacher로 → 새 KD)
- **Mixup 약하게** (α=0.05) — 강하면 손해지만 약하면 도움 가능

## 9. 백그라운드 프로세스 + 파일

### 실행 중
- `_ta_experiments.py` (PID 살아있음): TA grid phase 1 (12/12 완료 임박)
- `_aug_phase2.py` (대기 중): phase 1 끝나면 자동 시작 (6 experiments)

### Monitor task IDs
- `bvajkm4tt`: TA experiments stdout watcher

### 결과 위치
- `/home/jungwonchun/ml/ta_experiments/*.json`: 각 실험 결과
- `/home/jungwonchun/ml/ta_experiments/ta_results_all.json`: phase 2 끝나면 종합
- `/home/jungwonchun/ml/ta_experiments/best_overall.onnx`: 최종 best 모델

### 핵심 파일
- `/home/jungwonchun/ml/mega_kd/teacher_convnext.pth`: ConvNeXt teacher
- `/home/jungwonchun/ml/mega_kd/best_student.onnx`: 현재 production 모델 (v20)
- `/home/jungwonchun/ml/_kaggle_weights/best_student_kd_convnext.onnx`: dataset 업로드용
- `/home/jungwonchun/ml/_kaggle_kernel/submit_fastvit_t12.ipynb`: kernel용 제출 노트북

## 10. 오늘 제출 현황

```
2026-05-12 오늘 사용: 1회 (v20 = 91.11)
남음: 4회
```

## 11. 사용자 지시사항

- **Submit은 무조건 사용자 OK 받음** (이거 외엔 자동 진행 OK)
- **수동 라벨링은 안 함** (ML only, 공정한 경쟁)
- **학습 시간 무관**, 안정적인 성능 우선
- TA 팁 기반 (augmentation matching test distribution, Linear Probe → Full Finetune 점진적)
