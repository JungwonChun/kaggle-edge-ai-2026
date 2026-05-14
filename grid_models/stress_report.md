# Stress Evaluation Report

Generated: 2026-05-09 23:43:25
Total models evaluated: 16

## Ranking by stress-averaged Macro-F1
(stress_avg = mean F1 over motion_blur_k15 + motion_blur_k23 + gaussian_noise + jpeg_q30)

| rank | model | clean | blur15 | blur23 | noise | jpeg30 | **stress_avg** | weakest class |
|------|-------|-------|--------|--------|-------|--------|----------------|---------------|
| 1 | fastvit-sa12_seed1 | 100.00 | 99.08 | 98.15 | 98.88 | 94.43 | **97.64** | pitted_surface (95.6) |
| 2 | fastvit-t12_seed2 | 100.00 | 100.00 | 96.83 | 98.15 | 93.80 | **97.20** | crazing (91.4) |
| 3 | fastvit-t12_seed1 | 100.00 | 99.63 | 96.09 | 100.00 | 92.55 | **97.07** | pitted_surface (91.1) |
| 4 | efficientformerv2-s1_seed42 | 100.00 | 96.64 | 93.53 | 97.59 | 100.00 | **96.94** | rolled-in_scale (87.4) |
| 5 | fastvit-t12_seed42 | 100.00 | 98.15 | 93.55 | 99.44 | 94.88 | **96.51** | pitted_surface (88.5) |
| 6 | mobilenetv4-conv-medium_seed42 | 99.44 | 95.87 | 91.70 | 97.44 | 97.79 | **95.70** | inclusion (79.0) |
| 7 | fastvit-sa12_seed42 | 100.00 | 97.59 | 96.70 | 95.17 | 91.31 | **95.19** | rolled-in_scale (93.1) |
| 8 | mobilenetv4-conv-medium_seed1 | 97.22 | 96.28 | 92.03 | 96.29 | 96.10 | **95.18** | pitted_surface (87.6) |
| 9 | mobilenetv4-conv-medium_seed2 | 97.22 | 95.74 | 90.41 | 97.22 | 97.22 | **95.15** | inclusion (80.9) |
| 10 | fastvit-t12_seed0 | 100.00 | 95.76 | 93.83 | 97.15 | 93.06 | **94.95** | pitted_surface (85.6) |
| 11 | efficientformerv2-s1_seed2 | 100.00 | 96.83 | 94.66 | 94.07 | 93.90 | **94.86** | pitted_surface (91.2) |
| 12 | efficientformerv2-s1_seed1 | 100.00 | 97.60 | 88.36 | 95.95 | 97.23 | **94.79** | pitted_surface (75.6) |
| 13 | fastvit-sa12_seed2 | 100.00 | 96.80 | 91.62 | 98.70 | 91.11 | **94.56** | rolled-in_scale (78.3) |
| 14 | mobilenetv4-conv-medium_seed0 | 94.92 | 92.33 | 83.78 | 94.55 | 95.48 | **91.54** | crazing (73.7) |
| 15 | fastvit-sa12_seed0 | 100.00 | 88.60 | 81.48 | 95.88 | 87.06 | **88.25** | crazing (63.8) |
| 16 | efficientformerv2-s1_seed0 | 100.00 | 90.58 | 86.12 | 97.56 | 78.55 | **88.20** | rolled-in_scale (65.6) |

## Top 5 — per-class F1 under motion blur k=23

| model | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|-------|------|------|------|------|------|------|
| fastvit-sa12_seed1 | 100.0 | 96.1 | 99.4 | 95.6 | 98.9 | 98.9 |
| fastvit-t12_seed2 | 91.4 | 99.5 | 100.0 | 98.3 | 91.7 | 100.0 |
| fastvit-t12_seed1 | 98.9 | 96.1 | 100.0 | 91.1 | 91.6 | 98.9 |
| efficientformerv2-s1_seed42 | 89.6 | 91.0 | 100.0 | 93.7 | 87.4 | 99.4 |
| fastvit-t12_seed42 | 93.4 | 89.1 | 100.0 | 88.5 | 92.7 | 97.7 |