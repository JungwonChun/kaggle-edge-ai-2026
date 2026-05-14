"""Grid search: model × LR (and optionally other HPs) with aug_neudet + ConvNeXt-T KD.

For each (timm_id, input_size, lr), train + record val F1 + benchmark.
Pick best LR per model. Save winners (ONNX + checkpoint) to diverse/.

Why grid: ConvNeXt-V2 family needs LR=1e-4ish, FastViT needs LR=1e-3,
EfficientNet around 5e-4. One-size LR fails for some.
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
EPOCHS = 30                     # ↓ for grid; val saturates fast for working configs
BATCH_SIZE = 32
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
TEACHER_INPUT = 224
KD_ALPHA = 0.3
KD_T = 4.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# LR grid — per family
LR_GRID_DEFAULT = [1e-4, 3e-4, 1e-3]
LR_GRID_CONVNEXTV2 = [3e-5, 1e-4, 3e-4]   # LayerNorm + smaller models, lower LRs

# (timm_id, input_size, label, lr_list_override)
CANDIDATES = [
    # ConvNeXt-V2 family (need lower LR)
    ('convnextv2_atto.fcmae_ft_in1k',              128, 'convnextv2_atto_128',   LR_GRID_CONVNEXTV2),
    ('convnextv2_femto.fcmae_ft_in1k',             128, 'convnextv2_femto_128',  LR_GRID_CONVNEXTV2),
    ('convnextv2_nano.fcmae_ft_in22k_in1k',        128, 'convnextv2_nano_128',   LR_GRID_CONVNEXTV2),
    # EfficientNet family (BN, robust to LR)
    ('efficientnet_b0.ra_in1k',                    128, 'effnet_b0_128',         LR_GRID_DEFAULT),
    ('tf_efficientnetv2_s.in21k_ft_in1k',          128, 'effnetv2_s_128',        LR_GRID_DEFAULT),
    # Distilled tiny / hybrid
    ('tiny_vit_5m_224.in1k',                       128, 'tinyvit_5m_128',        LR_GRID_DEFAULT),
    ('mobilevitv2_100.cvnets_in1k',                128, 'mobilevitv2_128',       LR_GRID_DEFAULT),
    ('edgenext_small.usi_in1k',                    128, 'edgenext_s_128',        LR_GRID_DEFAULT),
    # Classic CNNs
    ('resnet50.a1_in1k',                           128, 'resnet50_128',          LR_GRID_DEFAULT),
    ('mobilenetv3_large_100.ra_in1k',              128, 'mnv3_large_128',        LR_GRID_DEFAULT),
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
    batches = []
    remain = 180
    while remain > 0:
        b = min(32, remain)
        batches.append(np.zeros((b, 3, input_size, input_size), dtype=np.float32))
        remain -= b
    _ = sess.run(None, {in_name: batches[0]})
    _ = sess.run(None, {in_name: batches[0]})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for b in batches:
            _ = sess.run(None, {in_name: b})
        times.append(time.perf_counter() - t0)
    return min(times)


def train_one(timm_id, input_size, label, lr, teacher):
    seed_everything(SEED)
    base_tf = aug_neudet()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, input_size, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(input_size)

    try:
        student = timm.create_model(timm_id, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    except Exception as e:
        return None, 0, {'error': f'create_model: {e}'}

    n_params = sum(p.numel() for p in student.parameters())
    optimizer = optim.AdamW(student.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=lr * 0.01)
    ema = EMA(student)

    best_f1 = -1
    best_state = None
    best_used_ema = False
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
        return None, n_params, {'error': f'train: {e}'}

    return best_state, n_params, {'best_f1': float(best_f1), 'used_ema': bool(best_used_ema)}


def export_and_bench(best_state, timm_id, input_size, label):
    m = timm.create_model(timm_id, pretrained=False, num_classes=NUM_CLASSES)
    m.load_state_dict(best_state)
    m.eval()
    reparameterize(m)
    onnx_path = OUT_DIR / f'{label}.onnx'
    dummy = torch.zeros(1, 3, input_size, input_size)
    with torch.inference_mode():
        torch.onnx.export(m, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    local_t = benchmark_onnx(onnx_path, input_size)
    return onnx_path, local_t


def main():
    print('Diverse model GRID search (model × LR)')
    print(f'Candidates: {len(CANDIDATES)}, epochs/run: {EPOCHS}')
    total_runs = sum(len(c[3]) for c in CANDIDATES)
    print(f'Total runs: {total_runs}\n')

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    grid_results = []     # all runs
    per_model_best = {}   # winner per model
    t_total = time.time()

    run_no = 0
    for timm_id, sz, label, lrs in CANDIDATES:
        print(f'\n=== {label}  ({timm_id} @ {sz}) ===')
        candidates = []
        for lr in lrs:
            run_no += 1
            print(f'  [run {run_no}/{total_runs}] lr={lr:.0e}')
            t0 = time.time()
            best_state, n_params, info = train_one(timm_id, sz, label, lr, teacher)
            dt = time.time() - t0
            if 'error' in info:
                print(f'    ERROR: {info["error"]}')
                grid_results.append({'name': label, 'lr': lr, 'error': info['error']})
                continue
            print(f'    val_f1={info["best_f1"]:.2f}  used_ema={info["used_ema"]}  '
                  f'params={n_params/1e6:.2f}M  time={dt:.0f}s')
            grid_results.append({'name': label, 'model_id': timm_id, 'input_size': sz,
                                 'lr': lr, 'val_f1': info['best_f1'],
                                 'used_ema': info['used_ema'],
                                 'params_M': n_params/1e6, 'train_sec': dt})
            candidates.append((info['best_f1'], lr, best_state, n_params))

        if not candidates:
            print(f'  {label}: ALL LRs FAILED')
            continue
        best_f1_v, best_lr, best_state, n_params = max(candidates, key=lambda x: x[0])
        print(f'  → best: lr={best_lr:.0e} val_f1={best_f1_v:.2f}')

        # Export + bench winner
        try:
            onnx_path, local_t = export_and_bench(best_state, timm_id, sz, label)
            torch.save({'state_dict': best_state, 'model_name': timm_id,
                        'input_size': sz, 'val_macro_f1': best_f1_v,
                        'best_lr': best_lr}, OUT_DIR / f'{label}.pth')
            info = {
                'name': label, 'model_id': timm_id, 'input_size': sz,
                'best_lr': best_lr, 'val_f1': float(best_f1_v),
                'params_M': float(n_params / 1e6),
                'local_180_sec': float(local_t),
                'kaggle_est_sec': float(local_t * 6.65),
                'onnx_size_mb': os.path.getsize(onnx_path) / 1e6,
                'onnx_path': str(onnx_path),
            }
            json.dump(info, open(OUT_DIR / f'{label}.json', 'w'), indent=2, default=str)
            per_model_best[label] = info
            print(f'  exported: local={local_t:.3f}s kaggle~{local_t*6.65:.2f}s')
        except Exception as e:
            print(f'  export failed: {e}')

    # Save full grid + summary
    json.dump(grid_results, open(OUT_DIR / 'grid_all_runs.json', 'w'), indent=2, default=str)
    json.dump(per_model_best, open(OUT_DIR / 'grid_winners.json', 'w'), indent=2, default=str)

    print(f'\n{"=" * 90}')
    print(f'{"name":>22} {"best_lr":>9} {"val":>7} {"params":>7} {"local":>8} {"kaggle":>8}')
    print('-' * 90)
    for name, r in sorted(per_model_best.items(), key=lambda x: -x[1]['val_f1']):
        print(f'{name:>22} {r["best_lr"]:>9.0e} {r["val_f1"]:>7.2f} '
              f'{r["params_M"]:>6.1f}M {r["local_180_sec"]:>7.3f}s '
              f'{r["kaggle_est_sec"]:>7.2f}s')

    failed_models = [c[2] for c in CANDIDATES if c[2] not in per_model_best]
    if failed_models:
        print(f'\nFailed: {failed_models}')
    print(f'\nTOTAL: {(time.time() - t_total)/60:.1f} min')


if __name__ == '__main__':
    main()
