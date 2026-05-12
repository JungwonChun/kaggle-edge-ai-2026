"""Model Soup v3 (raw final-epoch) — reparameterize-then-average for FastViT.

Fixes v1 (val collapsed to 34) by:
  1. Using only final-epoch EMA weights (timing consistency across seeds).
  2. Reparameterizing each model BEFORE extracting state_dict (single conv branch).
  3. Averaging reparam'd state_dicts (deterministic structure → safe average).
  4. Loading average into a model that's already been put in reparam'd mode.

Target: fastvit_t12 @ 128 (highest known hidden F1 = 0.9723 baseline).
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
OUT_DIR = ROOT / 'soup'
OUT_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
TEACHER_INPUT = 224
STUDENT_INPUT = 128
KD_ALPHA = 0.3
KD_T = 4.0
STUDENT_MODEL = 'fastvit_t12.apple_in1k'
SEEDS = [0, 1, 2, 42, 100]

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
    def __init__(self, root, base, student_size, teacher_size):
        self.dataset = datasets.ImageFolder(root)
        self.base = base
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
        return self._norm(img, self.s_sz), self._norm(img, self.t_sz), label


def make_eval_loader(size):
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return DataLoader(datasets.ImageFolder(VAL_DIR, transform=eval_tf),
                      batch_size=32, shuffle=False, num_workers=2, pin_memory=True)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
        preds.append(model(x).argmax(1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def train_seed_to_reparam_state(seed, teacher):
    """Train one seed, return reparam'd state_dict + val F1 (raw + reparam'd)."""
    seed_everything(seed)
    base_tf = aug_neudet()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, STUDENT_INPUT, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(STUDENT_INPUT)

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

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

    # Final-epoch: copy EMA weights into model (consistency across seeds)
    # ema.copy_to(student)  # use raw final-epoch instead
    raw_f1 = evaluate(student, val_loader)

    # Reparameterize in place
    n_rep = reparameterize(student)
    repar_f1 = evaluate(student, val_loader)

    # Extract reparam'd state_dict
    reparam_sd = {k: v.detach().clone().cpu() for k, v in student.state_dict().items()}
    return reparam_sd, float(raw_f1), float(repar_f1), int(n_rep)


def average_state_dicts(states):
    avg = {}
    for k in states[0].keys():
        tensors = [s[k] for s in states]
        if tensors[0].is_floating_point():
            avg[k] = torch.stack([t.float() for t in tensors]).mean(0).to(tensors[0].dtype)
        else:
            avg[k] = tensors[0]
    return avg


def main():
    print('Model Soup v3 (raw final-epoch) — reparam-then-average')
    print(f'Target: {STUDENT_MODEL} @ {STUDENT_INPUT}')
    print(f'Seeds: {SEEDS}, Epochs: {EPOCHS}\n')

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    seed_states = []
    seed_info = []
    t_total = time.time()
    for i, seed in enumerate(SEEDS, 1):
        print(f'[{i}/{len(SEEDS)}] seed={seed}')
        t0 = time.time()
        sd, raw_f1, repar_f1, n_rep = train_seed_to_reparam_state(seed, teacher)
        dt = time.time() - t0
        print(f'  raw_ema_f1={raw_f1:.3f}  reparam_f1={repar_f1:.3f}  n_rep={n_rep}  time={dt:.0f}s')
        seed_states.append(sd)
        seed_info.append({'seed': seed, 'raw_ema_f1': raw_f1, 'reparam_f1': repar_f1, 'train_sec': dt})

    # Average reparam'd states
    print(f'\nAveraging {len(seed_states)} reparam\'d state_dicts...')
    soup_sd = average_state_dicts(seed_states)

    # Build a fresh model, put it in reparam'd mode by loading any one trained state and reparam-ing,
    # then load the averaged state on top.
    soup_model = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    reparameterize(soup_model)  # in-place: now in reparam'd structure
    # Load averaged state — should be strict-compatible since structure is fixed by architecture
    missing, unexpected = soup_model.load_state_dict({k: v.to(DEVICE) for k, v in soup_sd.items()},
                                                     strict=False)
    if missing or unexpected:
        print(f'  load_state_dict: missing={len(missing)}  unexpected={len(unexpected)}')
        if missing[:3]: print(f'    sample missing: {missing[:3]}')
        if unexpected[:3]: print(f'    sample unexpected: {unexpected[:3]}')

    val_loader = make_eval_loader(STUDENT_INPUT)
    soup_f1 = evaluate(soup_model, val_loader)
    seed_repar_f1s = [s['reparam_f1'] for s in seed_info]
    print(f'\nSOUP val_f1 = {soup_f1:.3f}   (seeds reparam: {[f"{x:.2f}" for x in seed_repar_f1s]})')
    print(f'Mean seed reparam = {np.mean(seed_repar_f1s):.3f}  Δsoup = {soup_f1 - np.mean(seed_repar_f1s):+.3f}')

    # Save
    torch.save({'state_dict': soup_sd, 'model_name': STUDENT_MODEL,
                'input_size': STUDENT_INPUT, 'val_macro_f1': soup_f1,
                'seed_info': seed_info, 'is_reparam': True},
               OUT_DIR / 'soup_t12_128_v3.pth')

    # Export ONNX (already reparam'd)
    onnx_path = OUT_DIR / 'soup_t12_128_v3.onnx'
    soup_model.eval()
    dummy = torch.zeros(1, 3, STUDENT_INPUT, STUDENT_INPUT).to(DEVICE)
    with torch.inference_mode():
        torch.onnx.export(soup_model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(f'Exported {onnx_path}')

    # Benchmark
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    inputs = [np.zeros((min(32, 180-i*32), 3, STUDENT_INPUT, STUDENT_INPUT), dtype=np.float32) for i in range(6)]
    _ = sess.run(None, {'input': inputs[0]}); _ = sess.run(None, {'input': inputs[0]})
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        times.append(time.perf_counter() - t0)
    local_t = min(times)
    print(f'Local: {local_t:.3f}s   Kaggle est: ~{local_t * 6.65:.2f}s')

    json.dump({'soup_val_f1': float(soup_f1), 'seed_info': seed_info,
               'local_180_sec': float(local_t),
               'kaggle_est_sec': float(local_t * 6.65)},
              open(OUT_DIR / 'soup_v3_result.json', 'w'), indent=2)
    print(f'\nTOTAL: {(time.time() - t_total) / 60:.1f} min')


if __name__ == '__main__':
    main()
