"""Generate two training/inference notebooks for the Edge AI Challenge.

Outputs:
  - FastViT_T12.ipynb      (rank 1 backbone)
  - MobileNetV4_M.ipynb    (rank 2 backbone)

Notebooks share the same structure; only model-specific config differs.
"""
import nbformat as nbf
from pathlib import Path

ROOT = Path('/home/jungwonchun/ml')


def md(text: str):
    return nbf.v4.new_markdown_cell(text.lstrip('\n'))


def code(text: str):
    return nbf.v4.new_code_cell(text.lstrip('\n'))


# ---------- shared cell builders ----------
TITLE_TEMPLATE = """\
# 🚀 {pretty_name} — 학습 / 추론 노트북

**2026 Edge AI Challenge — NEU-DET 6-class 강철 표면 결함 분류**

- 백본: `{model_id}` ({n_params}M params, ImageNet top-1 {acc})
- 학습: GPU (CUDA), 추론: CPU (대회 채점 환경과 동일)
- 채점 공식: `Score = max(0, Macro_F1 × 100 − max(0, (T_inference − 1) × 2.5))`
- 베이스라인 대비 개선:
  - timm 기반 경량 백본 (ResNet50 → 7M~10M)
  - AdamW + cosine LR schedule + label smoothing
  - 강화된 motion blur aug (다중 kernel + 임의 각도) — hidden test 도메인 갭 대응
  - Macro-F1 기준 best 모델 저장
  - CPU 추론 셀이 Kaggle 채점 측정 패턴 그대로 따름 (load는 측정 밖)
"""


IMPORTS_CELL = """\
import os, time, random, math, json
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

import timm
from sklearn.metrics import f1_score


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


seed_everything(42)
print(f\"torch {torch.__version__} / timm {timm.__version__} / CUDA={torch.cuda.is_available()}\")
"""


def config_cell(model_id: str, ckpt_name: str, sub_name: str, input_size: int):
    return f"""\
# === 모델 / 학습 설정 ===
MODEL_NAME = '{model_id}'
INPUT_SIZE = {input_size}        # NEU-DET 원본은 200x200 → 224는 과한 업샘플
BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4

# === 경로 ===
DATA_ROOT = '/home/jungwonchun/ml/data/competition_dataset/NEU-DET_open'
TRAIN_DIR = f'{{DATA_ROOT}}/train/images'
VAL_DIR = f'{{DATA_ROOT}}/validation/images'
TEST_DIR = '/home/jungwonchun/ml/data/test/test/images'
SAVE_DIR = '/home/jungwonchun/ml'
CKPT_PATH = f'{{SAVE_DIR}}/{ckpt_name}'
SUBMISSION_PATH = f'{{SAVE_DIR}}/{sub_name}'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f\"Device: {{DEVICE}}\")
for p in (TRAIN_DIR, VAL_DIR, TEST_DIR):
    n = len(os.listdir(p)) if os.path.isdir(p) else 0
    print(f\"{{p}}  exists={{os.path.isdir(p)}}  items={{n}}\")
"""


AUG_CELL = """\
class RandomMotionBlur:
    \"\"\"다양한 kernel 크기 + 임의 각도의 motion blur.

    NEU-DET train/val은 깨끗하지만 hidden test에 약간의 motion blur가 있음.
    (실측: 강한 aug는 hidden 점수 ↓, 원본 aug 정도가 sweet spot)
    \"\"\"

    def __init__(self, kernel_sizes=(7, 11, 15, 19, 23), p=0.6):
        self.kernel_sizes = kernel_sizes
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        ks = random.choice(self.kernel_sizes)
        angle = random.uniform(-180.0, 180.0)
        kernel = np.zeros((ks, ks), dtype=np.float32)
        kernel[ks // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks / 2, ks / 2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ks, ks))
        kernel /= (kernel.sum() + 1e-8)
        img_np = np.array(img)
        blurred = cv2.filter2D(img_np, -1, kernel)
        return Image.fromarray(blurred)
"""


DATASET_CELL = """\
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    RandomMotionBlur(p=0.6),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])

eval_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.img_names = sorted(
            f for f in os.listdir(img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        )

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        name = self.img_names[idx]
        img = Image.open(os.path.join(self.img_dir, name)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, name


train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=eval_transform)
test_dataset = TestDataset(TEST_DIR, transform=eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True, drop_last=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=2, pin_memory=False)

NUM_CLASSES = len(train_dataset.classes)
CLASS_NAMES = train_dataset.classes
print(f\"클래스 ({NUM_CLASSES}): {CLASS_NAMES}\")
print(f\"train={len(train_dataset)}  val={len(val_dataset)}  test={len(test_dataset)}\")
"""


MODEL_CELL = """\
model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NUM_CLASSES)
model = model.to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f\"Model: {MODEL_NAME}  params={n_params / 1e6:.2f}M\")
"""


OPT_CELL = """\
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
"""


TRAIN_CELL = """\
def evaluate(model, loader):
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            out = model(imgs)
            preds_all.append(out.argmax(dim=1).cpu().numpy())
            labels_all.append(labels.cpu().numpy())
    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)
    acc = (preds == labels).mean() * 100
    f1 = f1_score(labels, preds, average='macro') * 100
    return acc, f1


best_f1 = 0.0
history = []
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss, n_batches = 0.0, 0
    pbar = tqdm(train_loader, desc=f\"Epoch {epoch:02d}/{EPOCHS}\", leave=False)
    for imgs, labels in pbar:
        imgs = imgs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1
    scheduler.step()

    val_acc, val_f1 = evaluate(model, val_loader)
    lr_now = scheduler.get_last_lr()[0]
    history.append({'epoch': epoch, 'loss': epoch_loss / n_batches,
                    'val_acc': val_acc, 'val_f1': val_f1, 'lr': lr_now})
    print(f\"[Ep {epoch:02d}] loss={epoch_loss / n_batches:.4f}  \"
          f\"val_acc={val_acc:.2f}%  val_macro_f1={val_f1:.2f}  lr={lr_now:.2e}\")

    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save({
            'state_dict': model.state_dict(),
            'model_name': MODEL_NAME,
            'class_names': CLASS_NAMES,
            'input_size': INPUT_SIZE,
            'val_macro_f1': best_f1,
            'epoch': epoch,
        }, CKPT_PATH)
        print(f\"  ✅ best 갱신: macro_f1={best_f1:.2f} → {CKPT_PATH}\")

print(f\"🎉 학습 완료. best val macro_f1={best_f1:.2f}\")
"""


INFER_MD = """\
## CPU 추론 + 제출 파일 생성

베이스라인 노트북의 측정 패턴을 그대로 따른다:

- **타이머 시작 전**: 모델 로드, `eval()`, warm-up
- **타이머 안**: DataLoader iteration + forward + argmax (180장)
- **타이머 종료 후**: CSV 저장

이렇게 해야 Kaggle 채점 환경에서의 `T_inference`와 같은 의미의 시간이 측정된다.
"""


INFER_CELL = """\
torch.set_num_threads(2)  # Kaggle CPU 환경(보통 2~4 코어) 보수적 설정
DEVICE_INFER = 'cpu'

# === 측정 밖: 모델 로드 + warm-up ===
ckpt = torch.load(CKPT_PATH, map_location=DEVICE_INFER)
infer_model = timm.create_model(
    ckpt['model_name'], pretrained=False, num_classes=len(ckpt['class_names'])
)
infer_model.load_state_dict(ckpt['state_dict'])
infer_model.eval()
infer_model.to(DEVICE_INFER)

# Reparameterizable 모델 fuse (FastViT 등) — 서브모듈 단위로 호출
# timm 1.0의 FastViT는 RepMixer/RepCPE 블록들이 각자 .reparameterize()를 갖는 구조
n_reparam = 0
for sub in infer_model.modules():
    if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
        try:
            sub.reparameterize()
            n_reparam += 1
        except Exception:
            pass
if n_reparam:
    print(f'✅ reparameterize 적용: {n_reparam}개 서브모듈')

# Warm-up (캐시/JIT 안정화) — 측정 밖
with torch.inference_mode():
    _ = infer_model(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))
    _ = infer_model(torch.zeros(BATCH_SIZE, 3, INPUT_SIZE, INPUT_SIZE))

# === 측정 시작 ===
predictions, image_ids = [], []
print('🚀 CPU 추론 시작...')
start_time = time.time()
with torch.inference_mode():
    for imgs, img_names in tqdm(test_loader, desc='Inference'):
        out = infer_model(imgs)
        preds = out.argmax(dim=1)
        predictions.extend(preds.numpy().tolist())
        image_ids.extend(img_names)
end_time = time.time()
# === 측정 종료 ===

total = end_time - start_time
ms_per_img = total * 1000 / len(test_dataset)
penalty = max(0.0, (total - 1.0) * 2.5)
val_f1 = float(ckpt['val_macro_f1'])
expected_score = max(0.0, val_f1 - penalty)
print(f'✅ 총 추론 시간: {total:.3f}초  ({ms_per_img:.2f} ms/장)')
print(f'   시간 페널티: {penalty:.2f} pt')
print(f'   val Macro-F1: {val_f1:.2f}  →  예상 점수 (val 기준): {expected_score:.2f}')
print('   ※ 실제 hidden test는 motion blur가 강해서 val보다 점수 떨어질 가능성 있음')

# 제출 CSV — 베이스라인과 동일하게 inference_time_sec를 모든 행에 broadcast.
# (공식 Evaluation은 첫 행만 채우라고 했지만 실제 채점기는 빈 셀을 null로 거부함.)
submission_df = pd.DataFrame({
    'Id': image_ids,
    'Expected': predictions,
    'inference_time_sec': round(total, 4),
})
submission_df.to_csv(SUBMISSION_PATH, index=False)
print(f'📝 저장: {SUBMISSION_PATH}')
submission_df.head()
"""


# ---------- compose notebooks ----------
def build_notebook(*, pretty_name, model_id, n_params, acc, ckpt_name, sub_name,
                   input_size):
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(TITLE_TEMPLATE.format(
            pretty_name=pretty_name, model_id=model_id,
            n_params=n_params, acc=acc,
        )),
        md('## 1. Imports & seed'),
        code(IMPORTS_CELL),
        md('## 2. Config & paths'),
        code(config_cell(model_id, ckpt_name, sub_name, input_size)),
        md('## 3. Augmentations (motion blur for domain gap)'),
        code(AUG_CELL),
        md('## 4. Datasets / DataLoaders'),
        code(DATASET_CELL),
        md('## 5. Model'),
        code(MODEL_CELL),
        md('## 6. Optimizer / scheduler / loss'),
        code(OPT_CELL),
        md('## 7. Training loop (Macro-F1 기준 best 저장)'),
        code(TRAIN_CELL),
        md('## 8. CPU 추론 + 제출 파일'),
        md(INFER_MD),
        code(INFER_CELL),
    ]
    nb['metadata'] = {
        'kernelspec': {
            'display_name': 'ml-edge',
            'language': 'python',
            'name': 'python3',
        },
        'language_info': {
            'name': 'python',
            'version': '3.11',
        },
    }
    return nb


fastvit_nb = build_notebook(
    pretty_name='FastViT-T12 (Apple, 2023)',
    model_id='fastvit_t12.apple_in1k',
    n_params='6.8',
    acc='79.1%',
    ckpt_name='best_fastvit_t12.pth',
    sub_name='submission_fastvit_t12.csv',
    input_size=192,
)

mobv4_nb = build_notebook(
    pretty_name='MobileNetV4-Conv-Medium (Google, 2024)',
    model_id='mobilenetv4_conv_medium.e500_r256_in1k',
    n_params='9.7',
    acc='79.9%',
    ckpt_name='best_mobilenetv4_m.pth',
    sub_name='submission_mobilenetv4_m.csv',
    input_size=224,
)


fastvit_path = ROOT / 'FastViT_T12.ipynb'
mobv4_path = ROOT / 'MobileNetV4_M.ipynb'
nbf.write(fastvit_nb, fastvit_path)
nbf.write(mobv4_nb, mobv4_path)
print(f'wrote {fastvit_path}')
print(f'wrote {mobv4_path}')
