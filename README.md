# Kaggle Edge AI Challenge 2026 — NEU-DET Steel Defect Classification

2026-1 Machine Learning In Practice 대회 진행 기록.

## 대회 개요
- **과제**: NEU-DET 6-class 강철 표면 결함 분류 (crazing / inclusion / patches / pitted_surface / rolled-in_scale / scratches)
- **환경**: Kaggle Code Competition, CPU only, Internet OFF
- **점수**: `max(0, Macro_F1 × 100 − max(0, (T − 1) × 2.5))`, 1초 budget, 2.5pt/sec 페널티, 30s DQ

## 핵심 문서
| 파일 | 내용 |
|---|---|
| [PROGRESS_REPORT.md](PROGRESS_REPORT.md) | 2026-05-12 시점 전체 진행 기록, 모든 제출 + grid search 결과 |
| [CHATGPT_BRIEF.md](CHATGPT_BRIEF.md) | ChatGPT 조언 요청용 종합 브리핑 |
| [COMPETITION.md](COMPETITION.md) | 대회 규정 + 환경 메모 |

## 검증된 최적 recipe
```python
# Augmentation (aug_neudet_paper)
RandomMotionBlur(p=0.6, kernel_sizes=(7,11,15,19,23))  # 핵심
RandomRotation(15°)
RandomHorizontalFlip + RandomVerticalFlip
ColorJitter(brightness=0.4, contrast=0.2)

# KD setup
teacher = ConvNeXt-Tiny @ 224 (val F1 = 100)
student = FastViT-T12 @ 128
α = 0.3 (hard CE) / 0.7 (KL soft), T = 4.0
mixed-input (teacher 224, student 128 동시 forward)
label_smoothing = 0.1
```

## Submission 이력

| ver | model | input | aug | KD | T (kaggle) | Score | hidden F1 |
|---|---|---|---|---|---|---|---|
| v1 | FastViT-T12 | 192 | original | X | 0.82s* | 89.53 | — |
| v9 | FastViT-T12 | 192 | strong | X | 4.80s | 81.61 | — |
| v10 | FastViT-T12 | 192 | original | X | 5.45s | 86.06 | — |
| v11 | T12 + SA12 ensemble | 192 | original | X | 12.22s | 64.70 | — |
| v12 | FastViT-T12 | 128 | original | X | 2.11s | 90.06 | — |
| v15 | FastViT-T12 | 128 | original | ResNet50 | 2.39s | 90.36 | 0.9384 |
| v20 | FastViT-T12 | 128 | original | ConvNeXt-T | 2.13s | 91.11 | 0.9392 |
| v25 | FastViT-T12 | 128 | aug_neudet | ConvNeXt-T | 2.42s | 93.68 | **0.9723** ⭐ |
| v26 | FastViT-T8d | 128 | aug_neudet | ConvNeXt-T | 1.38s | **94.59** ⭐ | 0.9554 |
| v31 | FastViT-SA12 | 96 | aug_neudet | ConvNeXt-T | 2.10s | 91.73 | 0.9448 |

*v1은 local CSV 시간

## 핵심 발견
1. **Motion blur 필수** — 없으면 stress 70-80, 있으면 98+ (정량 확인됨)
2. **aug_neudet recipe** (rotation 15° + brightness 0.4) → +3.3pt F1 (v20→v25 비교)
3. **강한 aug 손해** — Mixup + 강한 ColorJitter + Affine 합치면 -9.5pt (v9 실측)
4. **F1 천장 ~0.97** — T12 backbone + 128 input 조합
5. **ConvNeXt-T KD > ResNet50 KD** (+0.1 hidden F1)
6. **CPU EP > OpenVINO on Kaggle** (AMD EPYC 7B12 + AVX2, no AVX-512)
7. **Hidden 예측 proxy 어려움** — val 100 saturated, K-fold 도 saturated, 합성 stress는 hidden과 음의 상관 (Spearman ρ=-0.4)

## 실패한 시도 + 메커니즘
| 시도 | 결과 | 원인 |
|---|---|---|
| Model Soup (v1, raw avg) | val 34.47 | FastViT multi-branch 학습 weights 평균 → branch 충돌 |
| Model Soup (v3, EMA fix) | val 38.58 | 같은 BN 문제 |
| Model Soup (v4, BN recal) | val 96.13 | BN recal 작동했으나 individual mean(99.55) 못 넘음. seed 간 weight distance 너무 큼 |
| INT8 양자화 (dynamic) | val 28.50, +2.9s | FastViT custom op들 int8 fallback → fp32 변환 오버헤드 |
| INT8 양자화 (static) | val 67, +0.9s | 동일 |
| K-fold CV (proxy 시도) | 5 fold 모두 100/100 | val saturated → recipe 변별 불가 |
| Stress eval (synthetic) | hidden과 음의 상관 ρ=-0.4 | motion blur 합성 stress가 hidden 분포 다름 |

## 학습 스크립트
- [_mega_kd.py](_mega_kd.py) — multi-seed mega-KD (v20 학습)
- [_ta_experiments.py](_ta_experiments.py) / [_aug_phase2.py](_aug_phase2.py) — aug grid search (12+ recipe 비교)
- [_t8d_neudet.py](_t8d_neudet.py) — v26 학습 (T8d_128 + aug_neudet)
- [_strong_students.py](_strong_students.py) — 5종 backbone 비교 (SA12, EFv2, MNv4)
- [_soup_train.py](_soup_train.py) / [_soup_v2.py](_soup_v2.py) / [_soup_v3.py](_soup_v3.py) / [_soup_v4.py](_soup_v4.py) — Model Soup 시도 4종
- [_cv_eval.py](_cv_eval.py) — K-fold CV + TTA delta 측정
- [_hard_stress.py](_hard_stress.py) — 합성 stress eval + hidden과의 상관 분석
- [_quantize_v25.py](_quantize_v25.py) — INT8 양자화 (dynamic + static)

## 배포 스크립트
- [_make_submit_notebook.py](_make_submit_notebook.py) — Kaggle kernel notebook 생성
- [_make_torchscript.py](_make_torchscript.py) — TorchScript export

## 환경
- 로컬: RTX 5080 + miniforge, env `ml-edge`
- Kaggle: AMD EPYC 7B12 CPU, 4 threads, plain onnxruntime 1.26
- 데이터: data/competition_dataset/NEU-DET_open/{train,validation}/images
