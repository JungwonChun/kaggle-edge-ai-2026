"""HP grid for KD student — vary LR, KD_ALPHA, KD_T using stress-aware selection.

Reuses mega_kd's teacher (ConvNeXt-Tiny @ 224, val 100).
For each (LR, alpha, T) config:
  - Train FastViT-T12_128 student with mixed-input KD (seed=42, proven best)
  - 60 epochs, AdamW + cosine
  - raw/EMA fallback save (proven needed)
  - Stress-eval on val with multiple perturbations
  - Record stress_avg

Pick best config by stress_avg → export ONNX.

Grid: LR ∈ [5e-4, 1e-3, 2e-3] × ALPHA ∈ [0.1, 0.3, 0.5] × T ∈ [2, 4, 8] = 27 configs

Total time est: 27 × ~2.5 min = ~70 min.
"""
import os
import json
import time
import random
import io
import itertools
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import cv2
import timm
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
HP_DIR = ROOT / 'hp_grid'
HP_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
STUDENT_INPUT = 128
TEACHER_INPUT = 224

STUDENT_MODEL = 'fastvit_t12.apple_in1k'

# HP grid
LRS = [5e-4, 1e-3, 2e-3]
ALPHAS = [0.1, 0.3, 0.5]
TEMPERATURES = [2.0, 4.0, 8.0]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


# -------- EMA --------
class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.shadow_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
    def update(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            for n, b in model.named_buffers():
                if n in self.shadow_buffers and b.dtype == self.shadow_buffers[n].dtype:
                    self.shadow_buffers[n].copy_(b.detach())
    def copy_to(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    p.data.copy_(self.shadow[n])
            for n, b in model.named_buffers():
                if n in self.shadow_buffers:
                    b.data.copy_(self.shadow_buffers[n])


# -------- Augmentation (PIL only) --------
class RandomMotionBlur:
    def __init__(self, kernel_sizes=(7, 11, 15, 19, 23), p=0.6):
        self.kernel_sizes = kernel_sizes; self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        ks = random.choice(self.kernel_sizes)
        angle = random.uniform(-180, 180)
        kernel = np.zeros((ks, ks), dtype=np.float32)
        kernel[ks // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ks, ks))
        kernel /= kernel.sum() + 1e-8
        return Image.fromarray(cv2.filter2D(np.array(img), -1, kernel))


class DualResolutionDataset(Dataset):
    def __init__(self, root, base_pil_transform, student_size, teacher_size):
        self.dataset = datasets.ImageFolder(root)
        self.base = base_pil_transform
        self.s_sz = student_size
        self.t_sz = teacher_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
        self.erase = transforms.RandomErasing(p=0.25, scale=(0.02, 0.15))
    def __len__(self): return len(self.dataset)
    def _norm(self, pil_img, sz):
        img = pil_img.resize((sz, sz), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1))
    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.base(img)
        s = self._norm(img, self.s_sz)
        t = self._norm(img, self.t_sz)
        s = self.erase(s)
        return s, t, label


def make_base_transform():
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    ])


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            preds.append(model(x).argmax(dim=1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def make_eval_loader():
    eval_tf = transforms.Compose([
        transforms.Resize((STUDENT_INPUT, STUDENT_INPUT)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    return DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)


def train_one(lr, alpha, T, teacher, train_loader, val_loader, classes):
    seed_everything(SEED)
    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    ema = EMA(student)
    optimizer = optim.AdamW(student.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=lr * 0.01)

    best_f1 = 0
    best_state = None
    best_used_ema = False
    for epoch in range(1, EPOCHS + 1):
        student.train()
        for x_s, x_t, y in train_loader:
            x_s = x_s.to(DEVICE, non_blocking=True)
            x_t = x_t.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x_t)
            s_logits = student(x_s)
            hard = F.cross_entropy(s_logits, y, label_smoothing=LABEL_SMOOTHING)
            log_p_s = F.log_softmax(s_logits / T, dim=-1)
            p_t = F.softmax(t_logits / T, dim=-1)
            soft = F.kl_div(log_p_s, p_t, reduction='batchmean') * (T * T)
            loss = alpha * hard + (1 - alpha) * soft
            optimizer.zero_grad()
            loss.backward(); optimizer.step()
            ema.update(student)
        scheduler.step()
        raw_f1 = evaluate(student, val_loader)
        ema_model = deepcopy(student); ema.copy_to(ema_model)
        ema_f1 = evaluate(ema_model, val_loader)
        cand = max(raw_f1, ema_f1)
        if cand > best_f1:
            best_f1 = cand
            best_used_ema = ema_f1 >= raw_f1
            best_state = (ema_model.state_dict() if best_used_ema else student.state_dict())
    return best_f1, best_state, best_used_ema


# -------- Stress eval --------
def motion_blur_pil(ks):
    def f(img):
        angle = random.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), angle, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks))
        k /= k.sum() + 1e-8
        return Image.fromarray(cv2.filter2D(np.array(img), -1, k))
    return f

def gauss_noise_pil(sigma):
    def f(img):
        arr = np.array(img, dtype=np.float32)
        arr += np.random.randn(*arr.shape) * sigma
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return f

def jpeg_pil(q):
    def f(img):
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=q)
        buf.seek(0)
        return Image.open(buf).copy()
    return f

PERTURBS = {
    'clean': lambda img: img,
    'blur11': motion_blur_pil(11),
    'blur19': motion_blur_pil(19),
    'blur23': motion_blur_pil(23),
    'noise': gauss_noise_pil(8),
    'jpeg30': jpeg_pil(30),
}


def stress_eval(model):
    model.eval()
    val_ds = datasets.ImageFolder(VAL_DIR, transform=None)
    f1_per = {}
    for pname, pfn in PERTURBS.items():
        n_runs = 1 if pname in ('clean', 'jpeg30') else 3
        runs = []
        for run in range(n_runs):
            random.seed(run); np.random.seed(run)
            preds, labels = [], []
            for path, label in val_ds.samples:
                img = Image.open(path).convert('RGB')
                img = pfn(img)
                img = img.resize((STUDENT_INPUT, STUDENT_INPUT), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
                t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
                with torch.no_grad():
                    pred = model(t).argmax(dim=1).cpu().item()
                preds.append(pred); labels.append(label)
            f1 = f1_score(labels, preds, average='macro') * 100
            runs.append(f1)
        f1_per[pname] = float(np.mean(runs))
    stress_keys = [k for k in f1_per if k != 'clean']
    f1_per['stress_avg'] = float(np.mean([f1_per[k] for k in stress_keys]))
    return f1_per


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def export_onnx(state_dict, onnx_path):
    model = timm.create_model(STUDENT_MODEL, pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict)
    model.eval()
    n = reparameterize(model)
    dummy = torch.zeros(1, 3, STUDENT_INPUT, STUDENT_INPUT)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    return n


def main():
    print('=' * 70)
    print('HP grid: KD student tuning')
    print(f'Grid: LR={LRS} × ALPHA={ALPHAS} × T={TEMPERATURES} = {len(LRS)*len(ALPHAS)*len(TEMPERATURES)} configs')
    print(f'Seed: {SEED}, Epochs: {EPOCHS}')
    print('=' * 70)

    # Load teacher (frozen)
    print(f'\nLoading teacher: {TEACHER_CKPT}')
    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}')

    # Build dataset (reused across configs)
    base_tf = make_base_transform()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, STUDENT_INPUT, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader()
    classes = train_ds.dataset.classes

    results = []
    t_total = time.time()
    grid = list(itertools.product(LRS, ALPHAS, TEMPERATURES))
    for i, (lr, alpha, T) in enumerate(grid, 1):
        cfg_name = f'lr{lr:.0e}_a{alpha}_T{T:.0f}'
        print(f'\n[{i}/{len(grid)}] {cfg_name}  ({time.strftime("%H:%M:%S")})')
        ckpt_path = HP_DIR / f'{cfg_name}.pth'
        meta_path = HP_DIR / f'{cfg_name}.json'

        if meta_path.exists():
            print(f'  [SKIP] {cfg_name} (already done)')
            results.append(json.load(open(meta_path)))
            continue

        t_cfg = time.time()
        best_f1, best_state, best_used_ema = train_one(lr, alpha, T, teacher, train_loader, val_loader, classes)
        print(f'  best_val_f1={best_f1:.2f} (ema={best_used_ema}) train={time.time()-t_cfg:.0f}s')

        # Save best state
        torch.save({'state_dict': best_state, 'model_name': STUDENT_MODEL,
                    'class_names': classes, 'input_size': STUDENT_INPUT,
                    'val_macro_f1': best_f1, 'lr': lr, 'alpha': alpha, 'T': T,
                    'used_ema': best_used_ema}, ckpt_path)

        # Stress eval
        student = timm.create_model(STUDENT_MODEL, pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
        student.load_state_dict(best_state)
        f1_per = stress_eval(student)
        info = {'name': cfg_name, 'lr': lr, 'alpha': alpha, 'T': T,
                'val_macro_f1': best_f1, 'used_ema': best_used_ema, 'perturb_f1': f1_per}
        json.dump(info, open(meta_path, 'w'), indent=2, default=str)
        results.append(info)
        print(f'  stress_avg={f1_per["stress_avg"]:.2f}  perturb={f1_per}')

    # Compile
    results.sort(key=lambda r: -r['perturb_f1']['stress_avg'])
    print(f'\n{"=" * 70}')
    print(f'FINAL — sorted by stress_avg')
    print('=' * 70)
    print(f'{"rank":>4} {"lr":>8} {"alpha":>6} {"T":>4} {"val":>8} {"stress":>8} {"clean":>7} {"blur23":>7}')
    for i, r in enumerate(results, 1):
        print(f'{i:4d} {r["lr"]:>8.0e} {r["alpha"]:>6} {r["T"]:>4} {r["val_macro_f1"]:>8.2f} '
              f'{r["perturb_f1"]["stress_avg"]:>8.2f} {r["perturb_f1"]["clean"]:>7.2f} '
              f'{r["perturb_f1"]["blur23"]:>7.2f}')

    # Export best
    best = results[0]
    print(f'\nBEST: {best["name"]}  stress_avg={best["perturb_f1"]["stress_avg"]:.2f}')
    best_ckpt = HP_DIR / f'{best["name"]}.pth'
    best_onnx = HP_DIR / 'best_hp.onnx'
    bs = torch.load(best_ckpt, map_location='cpu')
    n = export_onnx(bs['state_dict'], best_onnx)
    print(f'Exported best → {best_onnx}  (reparam {n})')

    # Save summary
    json.dump(results, open(HP_DIR / 'hp_grid_results.json', 'w'), indent=2, default=str)

    print(f'\nTOTAL: {(time.time()-t_total)/60:.1f} min')


if __name__ == '__main__':
    main()
