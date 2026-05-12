"""Mega KD pipeline — stable + high-performance.

Phase 1: Strong teacher
  ConvNeXt-Tiny @ input=224 + EMA + 60 epochs + label smoothing
  → Should reach val 100 stably

Phase 2: Mixed-input KD students (4 seeds)
  FastViT-T12 @ input=128 student
  Each batch: same image → teacher input 224 + student input 128
  Same augmentation applied (PIL → resize twice)
  KD loss: alpha × CE + (1-alpha) × T² × KL(student/T, teacher/T)
  + EMA on student weights
  60 epochs each

Phase 3: Stress-aware selection
  Evaluate each student's EMA weights on val with multiple perturbations:
    clean, motion blur k=11/k=19/k=23, gaussian noise, jpeg q30
  Pick student with highest stress_avg F1

Phase 4: Export best student to ONNX

Outputs:
  mega_kd/teacher_convnext.pth (with EMA weights)
  mega_kd/student_seed{0,1,2,42}.pth (with EMA weights)
  mega_kd/student_eval.json (per-student stress F1)
  mega_kd/best_student.onnx
"""
import os
import json
import time
import random
import io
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
MEGA_DIR = ROOT / 'mega_kd'
MEGA_DIR.mkdir(exist_ok=True)
DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6

TEACHER_MODEL = 'convnext_tiny.in12k_ft_in1k'
STUDENT_MODEL = 'fastvit_t12.apple_in1k'
TEACHER_INPUT = 224
STUDENT_INPUT = 128

EPOCHS_TEACHER = 40
EPOCHS_STUDENT = 60
BATCH_SIZE = 32
LR_TEACHER = 1e-4    # ConvNeXt fine-tune은 lr 낮춰야 함 (AdamW + 1e-3은 features 깨짐)
LR_STUDENT = 1e-3    # FastViT는 1e-3 OK
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999    # 0.9995 → 0.999 (warm-up 더 빠름)

KD_ALPHA = 0.3
KD_T = 4.0

STUDENT_SEEDS = [0, 1, 2, 42]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


# -------- EMA helper --------
class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}
        # Track buffers (BN stats etc.) too
        self.shadow_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}

    def update(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            for n, b in model.named_buffers():
                if n in self.shadow_buffers and b.dtype == self.shadow_buffers[n].dtype:
                    self.shadow_buffers[n].copy_(b.detach())   # buffers (BN running stats): use latest

    def copy_to(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    p.data.copy_(self.shadow[n])
            for n, b in model.named_buffers():
                if n in self.shadow_buffers:
                    b.data.copy_(self.shadow_buffers[n])


# -------- augmentation (PIL-level only — resize done downstream) --------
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


# Base PIL transform (no resize, no tensor — applied to raw PIL)
def make_base_transform():
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    ])


# -------- Dual-resolution dataset for mixed-input KD --------
class DualResolutionDataset(Dataset):
    """Same augmentation, two output sizes."""
    def __init__(self, root, base_pil_transform, student_size, teacher_size,
                 add_random_erasing=True):
        self.dataset = datasets.ImageFolder(root)
        self.base = base_pil_transform
        self.student_size = student_size
        self.teacher_size = teacher_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
        self.erase = transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)) if add_random_erasing else None

    def __len__(self): return len(self.dataset)

    def _to_normalized(self, pil_img, size):
        img = pil_img.resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1))

    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.base(img)   # PIL aug (consistent)
        s = self._to_normalized(img, self.student_size)
        t = self._to_normalized(img, self.teacher_size)
        if self.erase is not None:
            # RandomErasing — apply to student only (teacher stays clean for stable signal)
            s = self.erase(s)
        return s, t, label


def make_eval_loader(input_size):
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    return DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            preds.append(model(x).argmax(dim=1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


# -------- Phase 1: Strong teacher --------
def train_teacher():
    ckpt = MEGA_DIR / 'teacher_convnext.pth'
    if ckpt.exists():
        print(f'[TEACHER] {ckpt.name} exists, skipping')
        return ckpt
    print(f'[TEACHER] Training {TEACHER_MODEL} @ input={TEACHER_INPUT} for {EPOCHS_TEACHER} epochs (with EMA)')
    seed_everything(42)

    # single-resolution dataset for teacher only
    train_tf = transforms.Compose([
        transforms.Resize((TEACHER_INPUT, TEACHER_INPUT)),
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    train_loader = DataLoader(datasets.ImageFolder(TRAIN_DIR, transform=train_tf),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(TEACHER_INPUT)

    model = timm.create_model(TEACHER_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    ema = EMA(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR_TEACHER, weight_decay=WEIGHT_DECAY)
    # 5-epoch warmup + cosine decay (ConvNeXt 안정성 위해)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=5),
            optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_TEACHER - 5, eta_min=LR_TEACHER * 0.01),
        ],
        milestones=[5],
    )
    best_f1 = 0
    best_raw_f1 = 0
    classes = train_loader.dataset.classes

    for epoch in range(1, EPOCHS_TEACHER + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
            ema.update(model)
        scheduler.step()
        # eval BOTH raw and EMA
        raw_f1 = evaluate(model, val_loader)
        ema_model = deepcopy(model); ema.copy_to(ema_model)
        val_f1 = evaluate(ema_model, val_loader)
        if epoch <= 5 or epoch % 5 == 0 or epoch == EPOCHS_TEACHER:
            print(f'  [Ep {epoch:02d}] raw={raw_f1:.2f}  EMA={val_f1:.2f}')
        # save the better of EMA or raw (in case EMA still warming up)
        candidate_f1 = max(val_f1, raw_f1)
        if candidate_f1 > best_f1:
            best_f1 = candidate_f1
            save_state = ema_model.state_dict() if val_f1 >= raw_f1 else model.state_dict()
            torch.save({'state_dict': save_state, 'model_name': TEACHER_MODEL,
                        'class_names': classes, 'input_size': TEACHER_INPUT,
                        'val_macro_f1': best_f1, 'epoch': epoch}, ckpt)
    print(f'[TEACHER] best EMA val_f1={best_f1:.2f}')
    return ckpt


# -------- Phase 2: Mixed-input KD students --------
def train_kd_student(teacher_ckpt, seed):
    out_ckpt = MEGA_DIR / f'student_seed{seed}.pth'
    if out_ckpt.exists():
        print(f'[STUDENT seed={seed}] {out_ckpt.name} exists, skipping')
        return out_ckpt
    print(f'[STUDENT seed={seed}] Training {STUDENT_MODEL} @ {STUDENT_INPUT} for {EPOCHS_STUDENT} epochs (mixed-input KD + EMA)')
    seed_everything(seed)

    # Teacher (frozen, EMA weights)
    tckpt = torch.load(teacher_ckpt, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Dual-resolution dataset
    base_tf = make_base_transform()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, STUDENT_INPUT, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(STUDENT_INPUT)
    classes = train_ds.dataset.classes

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    ema = EMA(student)
    optimizer = optim.AdamW(student.parameters(), lr=LR_STUDENT, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STUDENT, eta_min=LR_STUDENT * 0.01)

    best_f1 = 0
    for epoch in range(1, EPOCHS_STUDENT + 1):
        student.train()
        epoch_loss, n = 0.0, 0
        for x_s, x_t, y in train_loader:
            x_s = x_s.to(DEVICE, non_blocking=True)
            x_t = x_t.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x_t)
            s_logits = student(x_s)
            hard = F.cross_entropy(s_logits, y, label_smoothing=LABEL_SMOOTHING)
            log_p_s = F.log_softmax(s_logits / KD_T, dim=-1)
            p_t = F.softmax(t_logits / KD_T, dim=-1)
            soft = F.kl_div(log_p_s, p_t, reduction='batchmean') * (KD_T * KD_T)
            loss = KD_ALPHA * hard + (1 - KD_ALPHA) * soft
            optimizer.zero_grad()
            loss.backward(); optimizer.step()
            ema.update(student)
            epoch_loss += loss.item(); n += 1
        scheduler.step()
        # Eval BOTH raw and EMA — save the BETTER one (EMA might be undertrained)
        raw_f1 = evaluate(student, val_loader)
        ema_model = deepcopy(student); ema.copy_to(ema_model)
        ema_f1 = evaluate(ema_model, val_loader)
        if epoch <= 5 or epoch % 5 == 0 or epoch == EPOCHS_STUDENT:
            print(f'  [Ep {epoch:02d}] loss={epoch_loss/n:.3f} raw={raw_f1:.2f} EMA={ema_f1:.2f}')
        candidate_f1 = max(raw_f1, ema_f1)
        if candidate_f1 > best_f1:
            best_f1 = candidate_f1
            save_state = ema_model.state_dict() if ema_f1 >= raw_f1 else student.state_dict()
            torch.save({'state_dict': save_state, 'model_name': STUDENT_MODEL,
                        'class_names': classes, 'input_size': STUDENT_INPUT,
                        'val_macro_f1': best_f1, 'epoch': epoch, 'seed': seed,
                        'used_ema': bool(ema_f1 >= raw_f1),
                        'teacher_model': tckpt['model_name'],
                        'teacher_val_f1': tckpt['val_macro_f1']}, out_ckpt)
    print(f'[STUDENT seed={seed}] best EMA val_f1={best_f1:.2f}')
    return out_ckpt


# -------- Phase 3: Stress-aware selection --------
def stress_evaluate(model, perturbations):
    """Apply each perturbation to val set, measure F1, return mean."""
    model.eval()
    eval_tf = transforms.Compose([
        transforms.Resize((STUDENT_INPUT, STUDENT_INPUT)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_ds = datasets.ImageFolder(VAL_DIR, transform=None)  # raw PIL
    f1_per_perturb = {}

    for pname, pfn in perturbations.items():
        # Multiple repeats for stochastic perturbations
        n_runs = 1 if pname in ('clean', 'jpeg30') else 3
        f1_runs = []
        for run in range(n_runs):
            random.seed(run); np.random.seed(run)
            preds, labels = [], []
            for path, label in val_ds.samples:
                img = Image.open(path).convert('RGB')
                img = pfn(img)
                img = img.resize((STUDENT_INPUT, STUDENT_INPUT), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
                tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
                with torch.no_grad():
                    pred = model(tensor).argmax(dim=1).cpu().item()
                preds.append(pred); labels.append(label)
            f1 = f1_score(labels, preds, average='macro') * 100
            f1_runs.append(f1)
        f1_per_perturb[pname] = float(np.mean(f1_runs))
    return f1_per_perturb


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


def jpeg_pil(quality):
    def f(img):
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=quality)
        buf.seek(0)
        return Image.open(buf).copy()
    return f


PERTURBATIONS = {
    'clean': lambda img: img,
    'blur11': motion_blur_pil(11),
    'blur19': motion_blur_pil(19),
    'blur23': motion_blur_pil(23),
    'noise': gauss_noise_pil(8),
    'jpeg30': jpeg_pil(30),
}


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def export_onnx(ckpt_path, onnx_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = timm.create_model(ckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    n = reparameterize(model)
    sz = ckpt['input_size']
    dummy = torch.zeros(1, 3, sz, sz)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(f'  exported {onnx_path}  (reparam {n})')


def main():
    print('=' * 70)
    print('Mega KD Pipeline')
    print(f'Teacher: {TEACHER_MODEL} @ {TEACHER_INPUT} ({EPOCHS_TEACHER} epochs)')
    print(f'Student: {STUDENT_MODEL} @ {STUDENT_INPUT} ({EPOCHS_STUDENT} epochs × {len(STUDENT_SEEDS)} seeds)')
    print(f'KD: alpha={KD_ALPHA}, T={KD_T}')
    print(f'EMA decay: {EMA_DECAY}')
    print('=' * 70)
    print()

    t_start = time.time()

    # Phase 1
    print('### Phase 1: Train teacher')
    t0 = time.time()
    teacher_ckpt = train_teacher()
    print(f'Phase 1 done ({(time.time()-t0)/60:.1f} min)\n')

    # Phase 2
    print('### Phase 2: Train students (multi-seed)')
    student_ckpts = {}
    for seed in STUDENT_SEEDS:
        t0 = time.time()
        ckpt = train_kd_student(teacher_ckpt, seed)
        student_ckpts[seed] = ckpt
        print(f'  seed={seed} done ({(time.time()-t0)/60:.1f} min)\n')

    # Phase 3
    print('### Phase 3: Stress-aware evaluation')
    eval_results = {}
    for seed, ckpt in student_ckpts.items():
        print(f'  Evaluating seed={seed}...')
        c = torch.load(ckpt, map_location=DEVICE)
        model = timm.create_model(c['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
        model.load_state_dict(c['state_dict'])
        f1s = stress_evaluate(model, PERTURBATIONS)
        stress_keys = [k for k in f1s if k != 'clean']
        f1s['stress_avg'] = float(np.mean([f1s[k] for k in stress_keys]))
        eval_results[seed] = {'val_macro_f1': c['val_macro_f1'], 'perturb_f1': f1s}
        print(f'    {f1s}')

    # Phase 4: pick best by stress_avg
    best_seed = max(eval_results.keys(), key=lambda s: eval_results[s]['perturb_f1']['stress_avg'])
    print(f'\n### BEST: seed={best_seed} (stress_avg={eval_results[best_seed]["perturb_f1"]["stress_avg"]:.2f})')

    # Save eval summary
    json.dump(eval_results, open(MEGA_DIR / 'student_eval.json', 'w'), indent=2, default=str)

    # Export best student
    best_ckpt = student_ckpts[best_seed]
    best_onnx = MEGA_DIR / 'best_student.onnx'
    print(f'\n### Phase 4: Export best student → {best_onnx.name}')
    export_onnx(best_ckpt, best_onnx)

    print(f'\nTOTAL: {(time.time()-t_start)/60:.1f} min')
    print(f'Best student: seed={best_seed}, val_f1={eval_results[best_seed]["val_macro_f1"]:.2f}, '
          f'stress_avg={eval_results[best_seed]["perturb_f1"]["stress_avg"]:.2f}')


if __name__ == '__main__':
    main()
