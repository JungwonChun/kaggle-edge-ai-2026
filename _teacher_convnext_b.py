"""Train stronger teacher: ConvNeXt-Base @ 224 (vs current Tiny @ 224).

Goal: replace ConvNeXt-Tiny teacher (val 100 but hidden ceiling for student = 0.97)
with ConvNeXt-Base teacher → potentially higher hidden F1 for student.
"""
import os, json, time, random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
import cv2
import timm
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
OUT_DIR = ROOT / 'teacher_v2'
OUT_DIR.mkdir(exist_ok=True)

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
EPOCHS = 40
WARMUP = 5
BATCH_SIZE = 16          # larger model, smaller batch
LR = 1e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
INPUT_SIZE = 224
TEACHER_MODEL = 'convnext_base.fb_in22k_ft_in1k'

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
    def __init__(self, p=0.6):
        self.kernel_sizes = (7, 11, 15, 19, 23); self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        ks = random.choice(self.kernel_sizes)
        kernel = np.zeros((ks, ks), dtype=np.float32)
        kernel[ks // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), random.uniform(-180, 180), 1.0)
        kernel = cv2.warpAffine(kernel, M, (ks, ks))
        kernel /= kernel.sum() + 1e-8
        return Image.fromarray(cv2.filter2D(np.array(img), -1, kernel))


def aug_train():
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE + 16, INPUT_SIZE + 16)),
        transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.8, 1.0)),
        RandomMotionBlur(p=0.6),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def aug_eval():
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
        preds.append(model(x).argmax(1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def main():
    print(f'Training stronger teacher: {TEACHER_MODEL} @ {INPUT_SIZE}')
    seed_everything(SEED)

    train_loader = DataLoader(datasets.ImageFolder(TRAIN_DIR, transform=aug_train()),
                              batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(datasets.ImageFolder(VAL_DIR, transform=aug_eval()),
                            batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = timm.create_model(TEACHER_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Teacher params: {n_params/1e6:.1f}M')

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # Warmup + cosine
    def lr_lambda(ep):
        if ep < WARMUP:
            return (ep + 1) / WARMUP
        return 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (ep - WARMUP) / (EPOCHS - WARMUP)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = EMA(model)

    best_f1 = -1
    best_state = None
    best_used_ema = False
    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=LABEL_SMOOTHING)
            optimizer.zero_grad()
            loss.backward(); optimizer.step()
            ema.update(model)
        scheduler.step()
        raw_f1 = evaluate(model, val_loader)
        ema_model = deepcopy(model); ema.copy_to(ema_model)
        ema_f1 = evaluate(ema_model, val_loader)
        cand = max(raw_f1, ema_f1)
        if epoch <= 5 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f'  [Ep {epoch:02d}] raw={raw_f1:.2f}  EMA={ema_f1:.2f}')
        if cand > best_f1:
            best_f1 = cand
            best_used_ema = ema_f1 >= raw_f1
            best_state = ema_model.state_dict() if best_used_ema else model.state_dict()
            best_state = {k: v.detach().clone() for k, v in best_state.items()}

    train_time = time.time() - t_start
    print(f'\nBest val_f1: {best_f1:.2f} (used_ema={best_used_ema}) train={train_time:.0f}s')

    torch.save({'state_dict': best_state, 'model_name': TEACHER_MODEL,
                'input_size': INPUT_SIZE, 'val_macro_f1': best_f1,
                'used_ema': best_used_ema}, OUT_DIR / 'teacher_convnext_base.pth')
    json.dump({'val_f1': float(best_f1), 'train_sec': float(train_time),
               'params_M': float(n_params/1e6), 'used_ema': bool(best_used_ema)},
              open(OUT_DIR / 'teacher_convnext_base.json', 'w'), indent=2)
    print('Saved teacher_convnext_base.pth')


if __name__ == '__main__':
    main()
