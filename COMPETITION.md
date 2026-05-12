# 2026 Edge AI Challenge — Steel Surface Defect Classification

> Kaggle: https://www.kaggle.com/competitions/2026-1-machine-learning-in-prace/
> 마감: **2026-05-22 14:59 KST** (Kaggle 제출), 학습+인퍼런스 코드 직접 제출: **5/15 ~ 5/17**
> 오늘: 2026-05-09 → **약 6-13일 남음**

---

## ⚠️ 가장 중요한 변경사항 (조교 공지 vs 공식 Kaggle)

조교(이규성, lgs2927@khu.ac.kr) 공지가 **공식 Kaggle Rules보다 우선**합니다. 공식 페이지는 아직 업데이트 안 됨.

| 항목 | 공식 Kaggle Rules (구) | 🚨 **조교 공지 (적용)** |
|------|----|----|
| 기준 추론 시간 | 60초 | **1초** |
| 초과 시 패널티 | 1초당 0.2점 | **1초당 2.5점** |
| 실격 기준 | 300초 초과 | **30초 초과** |

### 실제 적용 점수식
$$\text{Final Score} = \max\bigl(0,\ \text{Macro F1} \times 100 - \max(0, (T_{inf} - 1) \times 2.5)\bigr)$$
- $T_{inf} > 30$초 → **실격 (0점)**
- 180장 hidden test를 CPU로 1초 안에 → **장당 ≈5.5 ms**

> 참고: 현재 Kaggle 리더보드 상위권 (99.17 / 98.89 / 97.14 …)은 **구 규정** 기준이라 새 규정 들어가면 점수가 크게 떨어질 수 있음. 베이스라인 스코어는 약 68.82.

---

## 🎯 Task

- **분류 6 클래스**: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches (NEU-DET)
- **메트릭**: Macro F1 × 100 (속도 패널티 차감)
- **핵심 도메인 갭**: Train/Val은 **깨끗한** 이미지지만, **Hidden test는 모션 블러가 강하게 낀** 악조건
  → 강한 motion-blur augmentation이 점수에 직결

---

## 📋 공식 Rules 요약

### 평가 환경
- **Code Competition**: Kaggle Notebook에서 코드 실행하여 제출 (단순 CSV 업로드 ❌)
- **GPU 사용 금지**: 노트북 Accelerator 반드시 **`None (CPU)`**
- **Internet OFF**: 노트북 인터넷 차단 필수
- **일일 제출 5회**

### 데이터 / 모델
- **외부 데이터 금지**: 주최측 제공 NEU 데이터셋만 학습 사용 가능 (Augmentation은 적극 권장)
- **사전학습 가중치 OK** (ImageNet 등): 단 인터넷 차단이라 `Edge-AI-Weights` 캐글 데이터셋을 **Add Data**로 오프라인 로드해야 함
- **부정행위 방지**: 상위권 사후 코드 리뷰. `inference_time_sec` 하드코딩 적발 시 실격
- **1인 1계정**, **Private Sharing 금지**

---

## 📊 Data 구조 (다운로드 완료, 검증됨)

```
/home/jungwonchun/ml/data/
├── competition_dataset/NEU-DET_open/   ← 학습용 (라벨 있음)
│   ├── train/images/<class>/           1,440장 (240/class × 6)
│   ├── validation/images/<class>/      180장 (30/class × 6)
│   └── test/images/<class>/            12장 (Dummy, Kaggle 서버에서 치환)
└── test/test/images/                   ← 평탄 구조 (Dummy, 180장 test_001~test_180.jpg)
                                         실제 hidden test로 채점 시 치환됨
```
- **이미지**: 200×200 RGB JPG
- ⚠️ **여기 있는 test는 dummy.** 실제 hidden test는 Kaggle 서버에서 치환된 모션 블러 데이터 (180장 평탄 가정)

### 베이스라인 노트북 → 로컬 경로 매핑
| 노트북 변수 | 로컬 실제 경로 |
|------------|----------------|
| `BASE_DIR = './NEU-DET'` | `/home/jungwonchun/ml/data/competition_dataset/NEU-DET_open` |
| `TRAIN_DIR` | `<BASE>/train/images` |
| `VAL_DIR` | `<BASE>/validation/images` |
| `TEST_DIR` | `/home/jungwonchun/ml/data/test/test/images` |
| `'/content/Best Model.pth'` | `./best_model.pth` ⚠️ 콜랩 경로 하드코딩 수정 필요 |

---

## 📤 Submission CSV 포맷

| Id | Expected | inference_time_sec |
|----|----------|---------------------|
| `test_001.jpg` | `4` | `0.85` ← **첫 행에만** 기록 |
| `test_002.jpg` | `0` | (비움) |
| `test_003.jpg` | `0` | (비움) |

- `Expected`: 0~5 (`ImageFolder.classes` 사전순 인덱스)
  - `0=crazing, 1=inclusion, 2=patches, 3=pitted_surface, 4=rolled-in_scale, 5=scratches`
- `inference_time_sec`: **첫 행에만 총 추론 시간(초) 기록**, 이후 행은 빈칸 (베이스라인 노트북은 모든 행에 같은 값을 적는데, 공식 포맷은 첫 행만임 — 수정 필요할 수도, 둘 다 처리할 수 있는지 미확인)

---

## 🏗️ 베이스라인 분석 (`Baseline 2026-01.ipynb`)

- **Backbone**: torchvision `resnet50` (ImageNet1K_V1 pretrained) — **새 1초 규정 하에서는 거의 불가능**
- **Head**: `nn.Linear(2048, 6)`
- **Aug**: `RandomConveyorBeltMotionBlur` (커스텀 motion blur), `RandomHorizontalFlip`
- **Resize**: 224×224
- **Optim**: Adam lr=1e-3, CrossEntropy, 5 epochs, batch_size=32
- **베이스라인 결과**: val acc 85.56% (노트북상 / **leaderboard 점수 ~68.8 추정**)

### 주요 결함
1. ResNet50은 **CPU 1초 / 180장** 기준으로 약 30~50초 걸림 — **사실상 실격**
2. 콜랩 경로 (`/content/Best Model.pth`) 하드코딩 → 로컬에선 수정 필요
3. submission의 `inference_time_sec`을 모든 행에 채우는데 공식 포맷은 첫 행만
4. 5 epoch만으로는 변동 큼 / Adam lr=1e-3은 pretrained에 너무 큼
5. Train(깨끗) ↔ Test(모션 블러) 갭에 대한 augmentation이 약함

---

## 🛠️ 환경 (✅ 설치 완료, 검증됨)

- **GPU (학습용)**: NVIDIA RTX 5080 (16GB, sm_120 Blackwell), Driver 590.48, CUDA 13.1
- **추론 (제출용)**: Kaggle Notebook **CPU 전용**
- **conda env**: `ml-edge` at `/home/jungwonchun/miniforge3/envs/ml-edge` (Python 3.11.15)
- **PyTorch**: `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128` (sm_120 native)
- **기타**: timm 1.0.27, opencv-python 4.13, pandas 3.0, sklearn 1.8, kaggle 2.1.2
- **GPU 검증**: Conv2d + ResNet50 forward 모두 정상

### 실행
```bash
# 활성화
conda activate ml-edge
# 또는 직접
/home/jungwonchun/miniforge3/envs/ml-edge/bin/python <script>
```

### Kaggle CLI
- ✅ 인증 완료 (`~/.kaggle/access_token`에 KGAT 토큰)
- 데이터: `kaggle competitions download -c 2026-1-machine-learning-in-prace`
- 제출 (Code Competition이라 단순 CSV는 안 됨, 노트북 파일 제출):
  `kaggle competitions submit -c 2026-1-machine-learning-in-prace -f <notebook>.ipynb -m "msg"`

---

## 🧠 모델 전략 (1초 제약 하에서)

### 핵심 인사이트
- **180 imgs / 1 sec ≈ 5.5 ms/img on CPU** → ResNet/ViT 계열 절대 불가
- 도메인 갭: Train(깨끗) ↔ Test(모션 블러) → augmentation이 정확도의 큰 부분
- 주최측이 **Knowledge Distillation을 명시적으로 권장**

### 추천 백본 후보 (CPU 추론 빠른 순)
| 모델 | 파라미터 | CPU 추론(예상, 1장 224²) |
|------|---------|--------------------------|
| MobileNetV3-Small | 2.5M | ~5–10 ms |
| MobileNetV3-Large | 5.5M | ~15–25 ms |
| EfficientNet-Lite0 | 4.7M | ~10–20 ms |
| ShuffleNet V2 0.5x | 1.4M | ~3–6 ms |
| MobileViT-XS | 2.3M | ~10 ms |
| Custom small CNN | <1M | ~2–5 ms |

→ 입력 사이즈 줄이기(224 → 128 또는 96)는 시간을 4×까지 단축 가능

### 추천 기법
1. **Knowledge Distillation** (Teacher: ResNet50/ConvNeXt, Student: MobileNetV3-Small) ← 주최측 권장
2. **강한 motion-blur augmentation** (커널 사이즈/방향 다양화, RandAugment, MixUp)
3. **Quantization** (INT8 PTQ, OpenVINO/ONNX Runtime)
4. **Smaller input** (128² 또는 96²)
5. **TorchScript / `torch.compile`** (단, Kaggle 노트북 환경에서 PyTorch 버전 확인 필요)
6. **Test-Time pre-deblur** (검토 가치, 추론 시간 비용 ↑)

---

## ✅ 현재까지 진행 상황 (2026-05-09)

- [x] 베이스라인 노트북 분석
- [x] conda env `ml-edge` + torch cu128 설치 + GPU 검증
- [x] Kaggle CLI 인증 (KGAT)
- [x] 대회 데이터 다운로드 + 압축 해제 + 구조 검증
- [x] 공식 규정 / 평가식 / 데이터 설명 페이지 모두 fetch
- [x] 조교 공지로 변경된 새 평가 기준 파악
- [ ] 베이스라인을 로컬 환경 맞춰 수정 + 1 epoch 빠르게 검증
- [ ] 새 모델 학습 (사용자 협의 후)

## 📂 작업 파일

```
/home/jungwonchun/ml/
├── Baseline 2026-01.ipynb              # 원본 베이스라인 (콜랩용)
├── COMPETITION.md                       # ← 이 파일
├── 2026-1-machine-learning-in-prace.zip # 데이터 zip (백업)
├── data/                                # 압축 해제된 데이터
│   ├── competition_dataset/NEU-DET_open/{train,validation,test}/images/...
│   └── test/test/images/test_*.jpg
└── kaggle_pages/                        # Kaggle 공식 페이지 텍스트 백업
    ├── Description.txt
    ├── Evaluation.txt
    ├── data-description.txt
    ├── rules.txt
    └── foundational-rules.txt
```
