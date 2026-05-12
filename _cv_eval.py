"""5-fold stratified CV for T12_128 + aug_neudet + ConvNeXt-T KD.

Measures OOF F1 with and without TTA on the SAME predictions, so the
TTA delta is a within-subject comparison (no train-time noise).

TTA = mean of softmax over [orig, hflip, vflip, hflip+vflip].

Run:
  python _cv_eval.py                  # baseline recipe
  python _cv_eval.py --teacher swin   # alternative teacher (future)
"""
import os
import json
import time
import random
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from PIL import Image
import cv2
import timm
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path('/home/jungwonchun/ml')
OUT_DIR = ROOT / 'cv_eval'
OUT_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
N_FOLDS = 5
EPOCHS = 30           # ↓ from 50; CV is for comparison, not absolute SOTA
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
STUDENT_INPUT = 128
TEACHER_INPUT = 224
KD_ALPHA = 0.3
KD_T = 4.0
STUDENT_MODEL = 'fastvit_t12.apple_in1k'

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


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


def aug_neudet():
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.2),
    ])


class DualResolutionDataset(Dataset):
    """Wraps a list of (path, label) tuples; returns student + teacher tensors."""
    def __init__(self, samples, base_pil_transform, student_size, teacher_size):
        self.samples = samples
        self.base = base_pil_transform
        self.s_sz = student_size
        self.t_sz = teacher_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
    def __len__(self): return len(self.samples)
    def _norm(self, pil_img, sz):
        img = pil_img.resize((sz, sz), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1))
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.base is not None:
            img = self.base(img)
        s = self._norm(img, self.s_sz)
        t = self._norm(img, self.t_sz)
        return s, t, label


class EvalDataset(Dataset):
    """Single-resolution eval (student only)."""
    def __init__(self, samples, size):
        self.samples = samples
        self.size = size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB').resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1)), label


@torch.no_grad()
def predict_softmax(model, loader, tta=False):
    """Returns (probs[N,C], labels[N])."""
    model.eval()
    all_p, all_y = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        logits_acc = torch.softmax(model(x), dim=1)
        if tta:
            logits_acc = logits_acc + torch.softmax(model(torch.flip(x, [3])), dim=1)
            logits_acc = logits_acc + torch.softmax(model(torch.flip(x, [2])), dim=1)
            logits_acc = logits_acc + torch.softmax(model(torch.flip(x, [2, 3])), dim=1)
            logits_acc = logits_acc / 4.0
        all_p.append(logits_acc.cpu().numpy())
        all_y.append(y.numpy())
    return np.concatenate(all_p), np.concatenate(all_y)


def f1_from_probs(probs, labels):
    preds = probs.argmax(axis=1)
    return f1_score(labels, preds, average='macro') * 100


def train_fold(samples_train, samples_val, teacher, fold_id):
    seed_everything(SEED + fold_id)
    train_ds = DualResolutionDataset(samples_train, aug_neudet(), STUDENT_INPUT, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    eval_ds = EvalDataset(samples_val, STUDENT_INPUT)
    eval_loader = DataLoader(eval_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

    best_f1 = -1
    best_probs_notta = None
    best_probs_tta = None
    best_labels = None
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
            log_p_s = F.log_softmax(s_logits / KD_T, dim=-1)
            p_t = F.softmax(t_logits / KD_T, dim=-1)
            soft = F.kl_div(log_p_s, p_t, reduction='batchmean') * (KD_T * KD_T)
            loss = KD_ALPHA * hard + (1 - KD_ALPHA) * soft
            optimizer.zero_grad()
            loss.backward(); optimizer.step()
            ema.update(student)
        scheduler.step()

        # Eval: try raw + EMA, take whichever gives higher non-TTA F1 as the snapshot
        raw_probs, raw_y = predict_softmax(student, eval_loader, tta=False)
        raw_f1 = f1_from_probs(raw_probs, raw_y)
        ema_model = deepcopy(student); ema.copy_to(ema_model)
        ema_probs, _ = predict_softmax(ema_model, eval_loader, tta=False)
        ema_f1 = f1_from_probs(ema_probs, raw_y)

        if ema_f1 >= raw_f1:
            snap_f1 = ema_f1
            snap_probs_notta = ema_probs
            snap_model_for_tta = ema_model
            snap_ema = True
        else:
            snap_f1 = raw_f1
            snap_probs_notta = raw_probs
            snap_model_for_tta = student
            snap_ema = False

        if snap_f1 > best_f1:
            best_f1 = snap_f1
            best_probs_notta = snap_probs_notta
            best_labels = raw_y
            best_used_ema = snap_ema
            # Compute TTA probs only at the new best (saves time)
            tta_probs, _ = predict_softmax(snap_model_for_tta, eval_loader, tta=True)
            best_probs_tta = tta_probs

    return {
        'fold': fold_id,
        'best_notta_f1': float(best_f1),
        'best_tta_f1': float(f1_from_probs(best_probs_tta, best_labels)),
        'used_ema': bool(best_used_ema),
        'probs_notta': best_probs_notta,
        'probs_tta': best_probs_tta,
        'labels': best_labels,
    }


def main():
    global EPOCHS, N_FOLDS
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--folds', type=int, default=N_FOLDS)
    args = parser.parse_args()
    EPOCHS = args.epochs; N_FOLDS = args.folds

    print(f'5-fold CV — {STUDENT_MODEL}@{STUDENT_INPUT}, {EPOCHS} epochs/fold, aug_neudet + ConvNeXt KD')
    t_start = time.time()

    # Build sample list from ImageFolder structure
    base_ds = datasets.ImageFolder(TRAIN_DIR)
    samples_all = base_ds.samples
    labels_all = np.array([s[1] for s in samples_all])
    classes = base_ds.classes
    print(f'Total samples: {len(samples_all)}, classes: {classes}')

    # Teacher (loaded once, frozen, reused across folds)
    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}')

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_results = []
    for fold_id, (idx_train, idx_val) in enumerate(skf.split(samples_all, labels_all), 1):
        print(f'\n[Fold {fold_id}/{N_FOLDS}]  train={len(idx_train)}  val={len(idx_val)}')
        samples_train = [samples_all[i] for i in idx_train]
        samples_val = [samples_all[i] for i in idx_val]
        t0 = time.time()
        r = train_fold(samples_train, samples_val, teacher, fold_id)
        r['train_time_sec'] = time.time() - t0
        print(f'  fold {fold_id}: notta={r["best_notta_f1"]:.3f}  tta={r["best_tta_f1"]:.3f}  '
              f'used_ema={r["used_ema"]}  time={r["train_time_sec"]:.0f}s')
        fold_results.append(r)

    # Per-fold and OOF
    notta_per_fold = [r['best_notta_f1'] for r in fold_results]
    tta_per_fold = [r['best_tta_f1'] for r in fold_results]
    notta_mean, notta_std = float(np.mean(notta_per_fold)), float(np.std(notta_per_fold))
    tta_mean, tta_std = float(np.mean(tta_per_fold)), float(np.std(tta_per_fold))

    # True OOF F1 (concat predictions across folds)
    all_p_notta = np.concatenate([r['probs_notta'] for r in fold_results])
    all_p_tta = np.concatenate([r['probs_tta'] for r in fold_results])
    all_y = np.concatenate([r['labels'] for r in fold_results])
    oof_notta = f1_from_probs(all_p_notta, all_y)
    oof_tta = f1_from_probs(all_p_tta, all_y)

    summary = {
        'student_model': STUDENT_MODEL,
        'student_input': STUDENT_INPUT,
        'epochs_per_fold': EPOCHS,
        'n_folds': N_FOLDS,
        'notta_per_fold': notta_per_fold,
        'tta_per_fold': tta_per_fold,
        'notta_mean': notta_mean, 'notta_std': notta_std,
        'tta_mean': tta_mean, 'tta_std': tta_std,
        'tta_delta_mean': tta_mean - notta_mean,
        'oof_notta_f1': float(oof_notta),
        'oof_tta_f1': float(oof_tta),
        'oof_tta_delta': float(oof_tta - oof_notta),
        'total_time_sec': time.time() - t_start,
    }

    print(f'\n{"=" * 60}')
    print(f'PER-FOLD:  notta {notta_mean:.3f}±{notta_std:.3f}   tta {tta_mean:.3f}±{tta_std:.3f}')
    print(f'OOF:       notta {oof_notta:.3f}             tta {oof_tta:.3f}')
    print(f'TTA delta: per-fold {tta_mean-notta_mean:+.3f}     OOF {oof_tta-oof_notta:+.3f}')
    print(f'Total: {(time.time()-t_start)/60:.1f} min')

    json.dump(summary, open(OUT_DIR / 'cv_baseline_tta.json', 'w'), indent=2)
    print(f'\nSaved → {OUT_DIR / "cv_baseline_tta.json"}')


if __name__ == '__main__':
    main()
