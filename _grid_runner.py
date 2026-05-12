"""Grid runner — train multiple (backbone × seed) combinations overnight.

For each cell:
  1. Train FastViT/MobileNetV4/EfficientFormerV2 with original (proven) aug
  2. Save best checkpoint by val Macro-F1
  3. Reparameterize + export ONNX (fp32)
  4. Benchmark CPU inference latency on 180 images
  5. Save metadata JSON

At the end: grid_summary.json + grid_summary.md ranking all runs.

Fault-tolerant: skips already-completed cells so re-running picks up where
it left off.
"""
import os
import json
import time
import random
import sys
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
import cv2
import timm
import onnxruntime as ort
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
GRID_DIR = ROOT / 'grid_models'
GRID_DIR.mkdir(exist_ok=True)

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4

# (model_id, input_size, params_M, imagenet_top1)
GRID_BACKBONES = [
    ('fastvit_t12.apple_in1k', 192, 6.8, 79.1),
    ('fastvit_sa12.apple_dist_in1k', 192, 10.9, 80.6),
    ('mobilenetv4_conv_medium.e500_r256_in1k', 224, 9.7, 79.9),
    ('efficientformerv2_s1.snap_dist_in1k', 224, 6.1, 79.0),
]
SEEDS = [0, 1, 2, 42]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class RandomMotionBlur:
    """Original proven aug — kernel 7~23, p=0.6."""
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
        return Image.fromarray(cv2.filter2D(img_np, -1, kernel))


def make_loaders(input_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader, train_ds.classes


def evaluate(model, loader):
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            preds_all.append(model(imgs).argmax(dim=1).cpu().numpy())
            labels_all.append(labels.cpu().numpy())
    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)
    acc = (preds == labels).mean() * 100
    f1 = f1_score(labels, preds, average='macro') * 100
    return acc, f1


def train_one(model_id: str, input_size: int, seed: int, ckpt_path: Path):
    seed_everything(seed)
    train_loader, val_loader, class_names = make_loaders(input_size)

    model = timm.create_model(model_id, pretrained=True, num_classes=NUM_CLASSES)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)

    best_f1 = 0.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for imgs, labels in train_loader:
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
        history.append({'epoch': epoch, 'loss': epoch_loss / n_batches,
                        'val_acc': val_acc, 'val_f1': val_f1})
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                'state_dict': model.state_dict(),
                'model_name': model_id,
                'class_names': class_names,
                'input_size': input_size,
                'val_macro_f1': best_f1,
                'epoch': epoch,
                'seed': seed,
            }, ckpt_path)
    return best_f1, history


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try:
                sub.reparameterize()
                n += 1
            except Exception:
                pass
    return n


def export_onnx(ckpt_path: Path, onnx_path: Path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = timm.create_model(ckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    n_reparam = reparameterize(model)
    input_size = ckpt['input_size']
    dummy = torch.zeros(1, 3, input_size, input_size)
    with torch.inference_mode():
        torch.onnx.export(
            model, dummy, str(onnx_path),
            input_names=['input'], output_names=['logits'],
            dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    return n_reparam


def benchmark_onnx(onnx_path: Path, input_size: int, n_imgs: int = 180,
                   batch: int = 32, n_runs: int = 3) -> float:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    inputs = [
        np.zeros((min(batch, n_imgs - i * batch), 3, input_size, input_size), dtype=np.float32)
        for i in range((n_imgs + batch - 1) // batch)
    ]
    _ = sess.run(None, {'input': inputs[0]})
    _ = sess.run(None, {'input': inputs[0]})
    times = []
    for _ in range(n_runs):
        t = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        times.append(time.perf_counter() - t)
    return min(times)


def eval_onnx_val(onnx_path: Path, input_size: int) -> float:
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    preds, labels = [], []
    for x, y in loader:
        out = sess.run(None, {'input': x.numpy()})[0]
        preds.append(out.argmax(axis=1)); labels.append(y.numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def cell_name(model_id: str, seed: int) -> str:
    short = model_id.split('.')[0].replace('_', '-')
    return f'{short}_seed{seed}'


def run_cell(model_id: str, input_size: int, seed: int, params_M: float, top1: float):
    name = cell_name(model_id, seed)
    ckpt = GRID_DIR / f'{name}.pth'
    onnx = GRID_DIR / f'{name}.onnx'
    meta = GRID_DIR / f'{name}.json'

    if meta.exists() and ckpt.exists() and onnx.exists():
        print(f'  [SKIP] {name} (already complete)')
        return json.load(open(meta))

    print(f'  [TRAIN] {name}  ({params_M:.1f}M, top-1={top1}%)')
    t0 = time.time()
    best_f1, history = train_one(model_id, input_size, seed, ckpt)
    train_time = time.time() - t0

    print(f'  [EXPORT ONNX] {name}')
    n_reparam = export_onnx(ckpt, onnx)

    print(f'  [BENCH] {name}')
    onnx_time = benchmark_onnx(onnx, input_size)
    onnx_val_f1 = eval_onnx_val(onnx, input_size)

    info = {
        'name': name,
        'model_id': model_id,
        'input_size': input_size,
        'params_M': params_M,
        'imagenet_top1': top1,
        'seed': seed,
        'val_macro_f1_pt': float(best_f1),
        'val_macro_f1_onnx': float(onnx_val_f1),
        'onnx_180_imgs_sec_local': float(onnx_time),
        'onnx_ms_per_img_local': float(onnx_time * 1000 / 180),
        'train_time_sec': float(train_time),
        'reparam_modules': int(n_reparam),
        'train_history': history,
    }
    json.dump(info, open(meta, 'w'), indent=2)
    print(f'  [DONE]  {name}: val_f1={best_f1:.2f} (onnx={onnx_val_f1:.2f}), '
          f'CPU 180imgs={onnx_time:.3f}s, train={train_time:.0f}s')
    return info


def compile_summary():
    rows = []
    for f in sorted(GRID_DIR.glob('*.json')):
        if f.name == 'grid_summary.json':
            continue
        try:
            rows.append(json.load(open(f)))
        except Exception:
            pass

    json.dump(rows, open(GRID_DIR / 'grid_summary.json', 'w'), indent=2, default=str)

    # Markdown table
    rows_sorted = sorted(rows, key=lambda r: -r['val_macro_f1_onnx'])
    lines = [
        '# Grid summary — sorted by val Macro-F1 (ONNX)',
        '',
        f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}',
        f'Total cells: {len(rows_sorted)}',
        '',
        '| rank | model | seed | val_F1 (pt) | val_F1 (onnx) | params | input | local_180_sec |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for i, r in enumerate(rows_sorted, 1):
        lines.append(
            f'| {i} | {r["model_id"]} | {r["seed"]} | '
            f'{r["val_macro_f1_pt"]:.2f} | {r["val_macro_f1_onnx"]:.2f} | '
            f'{r["params_M"]:.1f}M | {r["input_size"]} | '
            f'{r["onnx_180_imgs_sec_local"]:.3f} |'
        )
    (GRID_DIR / 'grid_summary.md').write_text('\n'.join(lines))
    print('\n=== SUMMARY ===')
    for ln in lines[5:]:
        print(ln)


def main():
    cells = [(mid, sz, sd, p, t)
             for (mid, sz, p, t) in GRID_BACKBONES
             for sd in SEEDS]
    print(f'Grid: {len(cells)} cells '
          f'({len(GRID_BACKBONES)} backbones × {len(SEEDS)} seeds)')
    print(f'Output: {GRID_DIR}')
    print()
    t_start = time.time()
    for i, (mid, sz, sd, p, t) in enumerate(cells, 1):
        print(f'[{i}/{len(cells)}] {time.strftime("%H:%M:%S")} '
              f'(elapsed: {(time.time() - t_start) / 60:.1f}min)')
        try:
            run_cell(mid, sz, sd, p, t)
        except Exception as e:
            print(f'  [FAIL] {mid} seed={sd}: {type(e).__name__}: {e}')
            import traceback
            traceback.print_exc()
        print()

    compile_summary()
    print(f'\nGrid done in {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':
    main()
