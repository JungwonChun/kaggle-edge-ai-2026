"""Model Soup training — multiple seeds, weight averaging.

Trains N seeds of (backbone, input_size) with aug_neudet + ConvNeXt-T KD,
then averages weights into single soup model. Inference cost = same as 1 model.

Targets:
  - fastvit_t12.apple_in1k @ 128  (v25 recipe, push F1 ceiling)
  - fastvit_t8d.apple_in1k  @ 128  (v26 recipe, push F1 ceiling)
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
KD_ALPHA = 0.3
KD_T = 4.0

SEEDS = [0, 1, 2, 42, 100]

# (timm_id, student_input, label)
TARGETS = [
    ('fastvit_t12.apple_in1k', 128, 'soup_t12_128'),
    ('fastvit_t8d.apple_in1k', 128, 'soup_t8d_128'),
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


def train_one_seed(timm_id, student_input, teacher, seed):
    seed_everything(seed)
    base_tf = aug_neudet()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, student_input, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(student_input)

    student = timm.create_model(timm_id, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

    best_f1 = -1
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
        cand_f1 = max(raw_f1, ema_f1)
        if cand_f1 > best_f1:
            best_f1 = cand_f1
            best_used_ema = ema_f1 >= raw_f1
            best_state = {k: v.detach().clone() for k, v in (ema_model.state_dict() if best_used_ema else student.state_dict()).items()}

    return best_state, float(best_f1), bool(best_used_ema)


def average_state_dicts(states):
    """Average values across state dicts. Skips non-floating buffers (e.g. ints)."""
    avg = {}
    keys = states[0].keys()
    for k in keys:
        tensors = [s[k] for s in states]
        if tensors[0].is_floating_point():
            avg[k] = torch.stack([t.float() for t in tensors]).mean(dim=0).to(tensors[0].dtype)
        else:
            avg[k] = tensors[0]  # int buffers (e.g. num_batches_tracked) — take first
    return avg


def soup_target(timm_id, student_input, label, teacher):
    print(f'\n{"=" * 70}')
    print(f'SOUP: {label}  ({timm_id} @ {student_input})')
    print('=' * 70)
    seed_states = []
    seed_f1s = []
    for i, seed in enumerate(SEEDS, 1):
        print(f'\n  [{i}/{len(SEEDS)}] seed={seed}')
        t0 = time.time()
        st, f1, used_ema = train_one_seed(timm_id, student_input, teacher, seed)
        dt = time.time() - t0
        print(f'    val_f1={f1:.3f}  used_ema={used_ema}  time={dt:.0f}s')
        seed_states.append(st)
        seed_f1s.append(f1)

    # Average weights
    soup_sd = average_state_dicts(seed_states)
    soup_model = timm.create_model(timm_id, pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    soup_model.load_state_dict(soup_sd)
    val_loader = make_eval_loader(student_input)
    soup_f1 = evaluate(soup_model, val_loader)
    print(f'\n  SOUP val_f1 = {soup_f1:.3f}  (seeds: {[f"{x:.2f}" for x in seed_f1s]})')

    # Save checkpoint (raw, pre-reparam)
    ckpt = OUT_DIR / f'{label}.pth'
    torch.save({'state_dict': soup_sd, 'model_name': timm_id,
                'input_size': student_input,
                'val_macro_f1': soup_f1, 'seed_f1s': seed_f1s}, ckpt)

    # Export ONNX (reparameterize for inference)
    onnx_model = timm.create_model(timm_id, pretrained=False, num_classes=NUM_CLASSES)
    onnx_model.load_state_dict(soup_sd)
    onnx_model.eval()
    n_rep = reparameterize(onnx_model)
    onnx_path = OUT_DIR / f'{label}.onnx'
    dummy = torch.zeros(1, 3, student_input, student_input)
    with torch.inference_mode():
        torch.onnx.export(onnx_model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(f'  exported {onnx_path}  (reparam {n_rep} submodules)')

    # Local benchmark
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    inputs = [np.zeros((min(32, 180-i*32), 3, student_input, student_input), dtype=np.float32) for i in range(6)]
    _ = sess.run(None, {'input': inputs[0]}); _ = sess.run(None, {'input': inputs[0]})
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        times.append(time.perf_counter() - t0)
    local_t = min(times)
    print(f'  local benchmark: {local_t:.3f}s  (kaggle est ~{local_t * 6.65:.2f}s)')

    return {
        'label': label, 'model_id': timm_id, 'input_size': student_input,
        'seed_f1s': seed_f1s, 'soup_val_f1': float(soup_f1),
        'local_180_sec': float(local_t), 'kaggle_est_sec': float(local_t * 6.65),
        'onnx_path': str(onnx_path),
    }


def main():
    print('Model Soup training pipeline')
    print(f'Seeds: {SEEDS}, Epochs: {EPOCHS} per seed')

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    results = []
    t_total = time.time()
    for timm_id, sz, label in TARGETS:
        try:
            r = soup_target(timm_id, sz, label, teacher)
            results.append(r)
        except Exception as e:
            print(f'FAILED {label}: {e}')
            import traceback; traceback.print_exc()

    json.dump(results, open(OUT_DIR / 'soup_results.json', 'w'), indent=2, default=str)
    print(f'\n{"=" * 70}')
    print(f'TOTAL: {(time.time() - t_total) / 60:.1f} min')
    for r in results:
        print(f'  {r["label"]:>15}: soup_val={r["soup_val_f1"]:.2f}  '
              f'local={r["local_180_sec"]:.3f}s  kaggle~{r["kaggle_est_sec"]:.2f}s')


if __name__ == '__main__':
    main()
