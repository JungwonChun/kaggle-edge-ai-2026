"""Train multiple strong student backbones with aug_neudet + KD.

Goal: find a student with higher F1 ceiling than FastViT-T12.
All candidates use:
  - Mixed-input KD (ConvNeXt-Tiny teacher @ 224)
  - aug_neudet_paper recipe (rotation 15° + brightness 0.4 + flip + motion blur)
  - 50 epochs, AdamW + cosine, EMA, raw/EMA save fallback

Candidates:
  - FastViT-SA12 @ 128 (Apple distill, ImageNet 80.6%)
  - FastViT-SA12 @ 96
  - EfficientFormerV2-S1 @ 128 (Snap distill, 79.0%)
  - EfficientFormerV2-S0 @ 128 (Snap distill, 75.7%, faster)
  - MobileNetV4-Conv-Medium @ 128 (Google 2024, 79.9%)
"""
import os
import json
import time
import random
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
OUT_DIR = ROOT / 'strong_students'
OUT_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
TEACHER_INPUT = 224

KD_ALPHA = 0.3
KD_T = 4.0

# (timm_id, student_input, label)
CANDIDATES = [
    ('fastvit_sa12.apple_dist_in1k',         128, 'sa12_128'),
    ('fastvit_sa12.apple_dist_in1k',         96,  'sa12_96'),
    ('efficientformerv2_s1.snap_dist_in1k',  128, 'efv2_s1_128'),
    ('efficientformerv2_s0.snap_dist_in1k',  128, 'efv2_s0_128'),
    ('mobilenetv4_conv_medium.e500_r256_in1k', 128, 'mnv4_med_128'),
]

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
    def __init__(self, root, base_pil_transform, student_size, teacher_size):
        self.dataset = datasets.ImageFolder(root)
        self.base = base_pil_transform
        self.s_sz = student_size
        self.t_sz = teacher_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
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
        return s, t, label


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            preds.append(model(x).argmax(dim=1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def make_eval_loader(input_size):
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    return DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def train_one(timm_id, student_input, label, teacher):
    ckpt_path = OUT_DIR / f'{label}.pth'
    onnx_path = OUT_DIR / f'{label}.onnx'
    meta_path = OUT_DIR / f'{label}.json'

    if meta_path.exists():
        print(f'  [SKIP] {label}')
        return json.load(open(meta_path))

    seed_everything(SEED)
    base_tf = aug_neudet()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, student_input, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(student_input)
    classes = train_ds.dataset.classes

    student = timm.create_model(timm_id, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    print(f'  Student params: {n_params/1e6:.2f}M')

    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

    best_f1 = 0
    best_state = None
    best_used_ema = False
    t_start = time.time()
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
        raw_f1 = evaluate(student, val_loader)
        ema_model = deepcopy(student); ema.copy_to(ema_model)
        ema_f1 = evaluate(ema_model, val_loader)
        cand = max(raw_f1, ema_f1)
        if cand > best_f1:
            best_f1 = cand
            best_used_ema = ema_f1 >= raw_f1
            best_state = ema_model.state_dict() if best_used_ema else student.state_dict()

    train_time = time.time() - t_start

    # Save checkpoint
    torch.save({'state_dict': best_state, 'model_name': timm_id,
                'class_names': classes, 'input_size': student_input,
                'val_macro_f1': best_f1, 'used_ema': best_used_ema}, ckpt_path)

    # Export ONNX
    model = timm.create_model(timm_id, pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(best_state)
    model.eval()
    n_repar = reparameterize(model)
    dummy = torch.zeros(1, 3, student_input, student_input)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)

    # Benchmark local
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    inputs = [np.zeros((min(32, 180-i*32), 3, student_input, student_input), dtype=np.float32) for i in range(6)]
    _ = sess.run(None, {'input': inputs[0]}); _ = sess.run(None, {'input': inputs[0]})
    times = []
    for _ in range(3):
        t = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        times.append(time.perf_counter() - t)
    local_time = min(times)
    kaggle_est = local_time * 6.65   # observed factor from v10

    info = {'name': label, 'model_id': timm_id,
            'input_size': student_input,
            'params_M': float(n_params / 1e6),
            'val_macro_f1': float(best_f1), 'used_ema': bool(best_used_ema),
            'train_time_sec': float(train_time),
            'local_180_sec': float(local_time),
            'kaggle_sec_est': float(kaggle_est),
            'onnx_path': str(onnx_path)}
    json.dump(info, open(meta_path, 'w'), indent=2, default=str)
    print(f'  val_f1={best_f1:.2f}  local={local_time:.3f}s  kaggle≈{kaggle_est:.2f}s  train={train_time:.0f}s')
    return info


def main():
    print('=' * 70)
    print('Strong student training (aug_neudet + KD with ConvNeXt-Tiny teacher)')
    print('=' * 70)

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    results = []
    t_start = time.time()
    for i, (timm_id, sz, label) in enumerate(CANDIDATES, 1):
        print(f'\n[{i}/{len(CANDIDATES)}] {label}  ({timm_id}, input={sz})')
        try:
            info = train_one(timm_id, sz, label, teacher)
            results.append(info)
        except Exception as e:
            print(f'  FAILED: {type(e).__name__}: {e}')
            import traceback
            traceback.print_exc()

    # Rank by val_f1 then by speed
    print(f'\n{"=" * 75}')
    print('FINAL — ranked by val_f1 then by speed')
    print('=' * 75)
    print(f'{"rank":>4} {"name":>15} {"params":>7} {"input":>5} {"val":>7} {"local":>7} {"kaggle":>7}')
    print('-' * 75)
    for i, r in enumerate(sorted(results, key=lambda r: (-r['val_macro_f1'], r['kaggle_sec_est'])), 1):
        print(f'{i:4d} {r["name"]:>15} {r["params_M"]:>7.1f}M {r["input_size"]:>5} '
              f'{r["val_macro_f1"]:>7.2f} {r["local_180_sec"]:>7.3f}s {r["kaggle_sec_est"]:>7.2f}s')

    json.dump(results, open(OUT_DIR / 'strong_students.json', 'w'), indent=2, default=str)
    print(f'\nTOTAL: {(time.time()-t_start)/60:.1f} min')


if __name__ == '__main__':
    main()
