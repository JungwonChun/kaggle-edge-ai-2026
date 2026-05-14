"""Train diverse model candidates with aug_neudet + ConvNeXt-T KD.

Outputs to /home/jungwonchun/ml/diverse/:
  - {label}.pth   : checkpoint
  - {label}.onnx  : reparameterized + exported
  - {label}.json  : per-model report (val F1, local time, params)
  - diverse_all.json : summary table

Then Kaggle commit per ONNX measures real inference time.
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
OUT_DIR = ROOT / 'diverse'
OUT_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# (timm_id, input_size, label)  — all 128 unless noted
CANDIDATES = [
    # ConvNeXt-V2 family (texture-strong, modern, quantizable)
    ('convnextv2_atto.fcmae_ft_in1k',              128, 'convnextv2_atto_128'),
    ('convnextv2_femto.fcmae_ft_in1k',             128, 'convnextv2_femto_128'),
    ('convnextv2_nano.fcmae_ft_in22k_in1k',        128, 'convnextv2_nano_128'),

    # EfficientNet family (industrial standard, BN-based, quantizable)
    ('efficientnet_b0.ra_in1k',                    128, 'effnet_b0_128'),
    ('tf_efficientnetv2_s.in21k_ft_in1k',          128, 'effnetv2_s_128'),

    # Distilled tiny / hybrid
    ('tiny_vit_5m_224.in1k',                       128, 'tinyvit_5m_128'),
    ('mobilevitv2_100.cvnets_in1k',                128, 'mobilevitv2_128'),
    ('edgenext_small.usi_in1k',                    128, 'edgenext_s_128'),

    # Classic strong baselines
    ('resnet50.a1_in1k',                           128, 'resnet50_128'),
    ('mobilenetv3_large_100.ra_in1k',              128, 'mnv3_large_128'),
]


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


def benchmark_onnx(onnx_path, input_size, n_runs=3):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    in_name = sess.get_inputs()[0].name
    # Build batches mimicking Kaggle 180-image loop
    batches = []
    remain = 180
    while remain > 0:
        b = min(32, remain)
        batches.append(np.zeros((b, 3, input_size, input_size), dtype=np.float32))
        remain -= b
    # Warmup
    _ = sess.run(None, {in_name: batches[0]})
    _ = sess.run(None, {in_name: batches[0]})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for b in batches:
            _ = sess.run(None, {in_name: b})
        times.append(time.perf_counter() - t0)
    return min(times)


def train_one(timm_id, input_size, label, teacher):
    meta_path = OUT_DIR / f'{label}.json'
    if meta_path.exists():
        print(f'  [SKIP] {label} (already done)')
        return json.load(open(meta_path))

    seed_everything(SEED)
    base_tf = aug_neudet()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, input_size, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(input_size)

    try:
        student = timm.create_model(timm_id, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    except Exception as e:
        return {'name': label, 'model_id': timm_id, 'error': f'create_model: {e}'}

    n_params = sum(p.numel() for p in student.parameters())
    print(f'  params: {n_params/1e6:.2f}M')

    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

    best_f1 = -1
    best_state = None
    best_used_ema = False
    t_start = time.time()
    try:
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
                best_state = (ema_model.state_dict() if best_used_ema else student.state_dict())
                best_state = {k: v.detach().clone() for k, v in best_state.items()}
    except Exception as e:
        return {'name': label, 'model_id': timm_id, 'error': f'train: {e}'}

    train_time = time.time() - t_start
    print(f'  best_val_f1={best_f1:.2f} (used_ema={best_used_ema}) train_time={train_time:.0f}s')

    # Export ONNX
    try:
        m = timm.create_model(timm_id, pretrained=False, num_classes=NUM_CLASSES)
        m.load_state_dict(best_state)
        m.eval()
        n_rep = reparameterize(m)
        onnx_path = OUT_DIR / f'{label}.onnx'
        dummy = torch.zeros(1, 3, input_size, input_size)
        with torch.inference_mode():
            torch.onnx.export(m, dummy, str(onnx_path),
                              input_names=['input'], output_names=['logits'],
                              dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                              opset_version=17, do_constant_folding=True, dynamo=False)
    except Exception as e:
        return {'name': label, 'model_id': timm_id, 'val_f1': float(best_f1),
                'params_M': float(n_params/1e6), 'error': f'export: {e}'}

    # Local benchmark
    try:
        local_t = benchmark_onnx(onnx_path, input_size)
    except Exception as e:
        local_t = -1
        print(f'  bench failed: {e}')

    # Save
    torch.save({'state_dict': best_state, 'model_name': timm_id,
                'input_size': input_size, 'val_macro_f1': best_f1,
                'used_ema': best_used_ema}, OUT_DIR / f'{label}.pth')

    info = {'name': label, 'model_id': timm_id, 'input_size': input_size,
            'params_M': float(n_params/1e6),
            'val_f1': float(best_f1), 'used_ema': bool(best_used_ema),
            'train_time_sec': float(train_time),
            'local_180_sec': float(local_t) if local_t > 0 else None,
            'kaggle_est_sec': float(local_t * 6.65) if local_t > 0 else None,
            'onnx_size_mb': os.path.getsize(onnx_path) / 1e6,
            'onnx_path': str(onnx_path)}
    json.dump(info, open(meta_path, 'w'), indent=2, default=str)
    print(f'  local={local_t:.3f}s  kaggle_est~{local_t*6.65:.2f}s  size={info["onnx_size_mb"]:.1f}MB')
    return info


def main():
    print('Diverse model training pipeline')
    print(f'Candidates: {len(CANDIDATES)}')

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    results = []
    t_total = time.time()
    for i, (timm_id, sz, label) in enumerate(CANDIDATES, 1):
        print(f'\n[{i}/{len(CANDIDATES)}] {label}  ({timm_id} @ {sz})')
        try:
            r = train_one(timm_id, sz, label, teacher)
            results.append(r)
        except Exception as e:
            print(f'  FAILED: {type(e).__name__}: {e}')
            results.append({'name': label, 'model_id': timm_id, 'error': str(e)})

    json.dump(results, open(OUT_DIR / 'diverse_all.json', 'w'), indent=2, default=str)
    print(f'\n{"=" * 80}')
    print(f'{"name":>22} {"params":>7} {"val_f1":>7} {"local":>8} {"kaggle":>8}')
    print('-' * 80)
    for r in sorted([r for r in results if 'error' not in r],
                    key=lambda r: -r.get('val_f1', 0)):
        local_s = f'{r["local_180_sec"]:.3f}s' if r.get('local_180_sec') else '  err'
        kag_s = f'{r["kaggle_est_sec"]:.2f}s' if r.get('kaggle_est_sec') else '  err'
        print(f'{r["name"]:>22} {r["params_M"]:>6.1f}M {r["val_f1"]:>7.2f} {local_s:>8} {kag_s:>8}')
    print(f'\nfailed: {[r["name"] for r in results if "error" in r]}')
    print(f'TOTAL: {(time.time() - t_total)/60:.1f} min')


if __name__ == '__main__':
    main()
