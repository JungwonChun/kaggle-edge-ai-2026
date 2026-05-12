"""Comprehensive speed × accuracy grid.

Phase 1: Train 5 model variants (skipping existing T12@192):
  - T12 @ 128, 160
  - T8d (distill) @ 128, 160, 192

Phase 2: For each model + inference config, measure:
  - val Macro-F1
  - local pipeline inference time (180 imgs)
  - Kaggle-equivalent time estimate (× 6.65 from v10 calibration)
  - expected Kaggle score under TA rule

Inference configs:
  - threads ∈ [2, 4, 8]
  - batch ∈ [32, 180]
  - provider ∈ [CPU, OpenVINO]   ← if OpenVINO works
  - ORT format conversion: separate test on top candidate

Output: speed_acc_grid.md (ranked by expected score) + JSON dump.
"""
import os
import json
import time
import random
import shutil
from pathlib import Path
from contextlib import contextmanager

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
SPEED_DIR = ROOT / 'speed_grid'
SPEED_DIR.mkdir(exist_ok=True)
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
SEED = 42  # consistent seed

KAGGLE_SCALE = 6.65   # local 0.82s → Kaggle 5.45s (v10 measured)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# -------- Phase 1: Training grid --------
TRAIN_GRID = [
    # (timm_id, input_size, label)
    ('fastvit_t12.apple_in1k', 128, 't12_128'),
    ('fastvit_t12.apple_in1k', 160, 't12_160'),
    # T12 192 — skip, use existing best_fastvit_t12.pth
    ('fastvit_t8.apple_dist_in1k', 128, 't8d_128'),
    ('fastvit_t8.apple_dist_in1k', 160, 't8d_160'),
    ('fastvit_t8.apple_dist_in1k', 192, 't8d_192'),
]

# Existing models to include
EXISTING = [
    ('fastvit_t12.apple_in1k', 192, 't12_192', ROOT / 'best_fastvit_t12.pth'),
]

# -------- Phase 2: Inference configs --------
INFER_CONFIGS = []
for threads in [2, 4, 8]:
    for batch in [32, 180]:
        for provider in ['CPU', 'OpenVINO']:
            INFER_CONFIGS.append({
                'threads': threads,
                'batch': batch,
                'provider': provider,
                'label': f't{threads}_b{batch}_{provider.lower()}',
            })


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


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


def make_loaders(input_size):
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
    return (DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=NUM_WORKERS, pin_memory=True),
            DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=NUM_WORKERS, pin_memory=True),
            train_ds.classes)


def evaluate_pt(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            preds.append(model(x).argmax(dim=1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def train_model(timm_id, input_size, ckpt_path):
    seed_everything(SEED)
    train_loader, val_loader, classes = make_loaders(input_size)
    model = timm.create_model(timm_id, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    best_f1 = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
        scheduler.step()
        val_f1 = evaluate_pt(model, val_loader)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({'state_dict': model.state_dict(), 'model_name': timm_id,
                        'class_names': classes, 'input_size': input_size,
                        'val_macro_f1': best_f1, 'epoch': epoch, 'seed': SEED}, ckpt_path)
    return best_f1


def reparameterize(model):
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize()
            except Exception: pass


def export_onnx(ckpt_path, onnx_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = timm.create_model(ckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    reparameterize(model)
    sz = ckpt['input_size']
    dummy = torch.zeros(1, 3, sz, sz)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)


def make_session(onnx_path, threads, provider):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == 'OpenVINO':
        if 'OpenVINOExecutionProvider' not in ort.get_available_providers():
            return None
        return ort.InferenceSession(str(onnx_path), so,
                                    providers=['OpenVINOExecutionProvider', 'CPUExecutionProvider'])
    return ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])


def get_test_files():
    d = ROOT / 'data/test/test/images'
    return sorted([str(d / f) for f in os.listdir(d) if f.lower().endswith('.jpg')])


def preprocess(path, input_size):
    img = Image.open(path).convert('RGB').resize((input_size, input_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return arr.transpose(2, 0, 1)


def bench_pipeline(sess, files, input_size, batch, n_runs=3):
    input_name = sess.get_inputs()[0].name
    # warmup
    for _ in range(2):
        for i in range(0, len(files), batch):
            arrs = [preprocess(f, input_size) for f in files[i:i+batch]]
            _ = sess.run(None, {input_name: np.stack(arrs, axis=0)})
    runs = []
    for _ in range(n_runs):
        t = time.perf_counter()
        for i in range(0, len(files), batch):
            arrs = [preprocess(f, input_size) for f in files[i:i+batch]]
            _ = sess.run(None, {input_name: np.stack(arrs, axis=0)})
        runs.append(time.perf_counter() - t)
    return min(runs)


def eval_onnx(onnx_path, input_size):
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


def expected_kaggle_score(val_f1, local_pipeline_sec):
    """Estimate Kaggle score under TA rule (1s budget, 2.5pt/sec).
    Uses scaling: local_sec * KAGGLE_SCALE → kaggle_sec.
    Note: F1 on Kaggle's hidden test ≠ val F1, but val is best proxy we have.
    Empirical observation: hidden_F1 ≈ val_F1 - 5~15pt."""
    kaggle_sec = local_pipeline_sec * KAGGLE_SCALE
    penalty = max(0.0, (kaggle_sec - 1.0) * 2.5)
    # use val_f1 as proxy (will overestimate but shows relative ranking)
    score = max(0.0, val_f1 - penalty)
    return kaggle_sec, penalty, score


def main():
    test_files = get_test_files()
    print(f'Test files: {len(test_files)}')
    print(f'OpenVINO available: {"OpenVINOExecutionProvider" in ort.get_available_providers()}')
    print()

    results = []

    # Phase 1: Train new models
    print('=' * 70)
    print('PHASE 1: Training new variants')
    print('=' * 70)
    trained = {}
    for timm_id, sz, label in TRAIN_GRID:
        ckpt = SPEED_DIR / f'{label}.pth'
        onnx_path = SPEED_DIR / f'{label}.onnx'
        if ckpt.exists() and onnx_path.exists():
            print(f'  [SKIP] {label} (exists)')
        else:
            print(f'  [TRAIN] {label}  (input={sz})')
            t0 = time.time()
            best_f1 = train_model(timm_id, sz, ckpt)
            print(f'    val_f1={best_f1:.2f}  train={time.time()-t0:.0f}s')
            export_onnx(ckpt, onnx_path)
            print(f'    exported {onnx_path.name}')
        trained[label] = {'timm_id': timm_id, 'input_size': sz,
                          'ckpt': ckpt, 'onnx': onnx_path}

    # Add existing
    for timm_id, sz, label, ckpt in EXISTING:
        onnx_path = SPEED_DIR / f'{label}.onnx'
        if not onnx_path.exists():
            export_onnx(ckpt, onnx_path)
        trained[label] = {'timm_id': timm_id, 'input_size': sz,
                          'ckpt': ckpt, 'onnx': onnx_path}
    print()

    # Phase 2: Eval each model's val F1 (once per model)
    print('=' * 70)
    print('PHASE 2: ONNX val F1')
    print('=' * 70)
    for label, info in trained.items():
        f1 = eval_onnx(info['onnx'], info['input_size'])
        info['val_f1'] = f1
        print(f'  {label}: val_f1={f1:.2f}')
    print()

    # Phase 3: Benchmark each model × inference config
    print('=' * 70)
    print('PHASE 3: Benchmark grid (model × inference config)')
    print('=' * 70)
    for label, info in trained.items():
        print(f'\n--- {label} ---')
        for cfg in INFER_CONFIGS:
            sess = make_session(info['onnx'], cfg['threads'], cfg['provider'])
            if sess is None:
                continue
            try:
                t = bench_pipeline(sess, test_files, info['input_size'], cfg['batch'])
            except Exception as e:
                print(f'    [{cfg["label"]}] FAILED: {type(e).__name__}: {e}')
                continue
            kaggle_sec, penalty, expected = expected_kaggle_score(info['val_f1'], t)
            row = {
                'model': label, 'timm_id': info['timm_id'],
                'input_size': info['input_size'],
                'val_f1': info['val_f1'],
                **cfg,
                'local_pipeline_sec': t,
                'kaggle_sec_est': kaggle_sec,
                'penalty_est': penalty,
                'expected_kaggle_score': expected,
            }
            results.append(row)
            print(f'  [{cfg["label"]:>15}]  local={t:.3f}s '
                  f'kaggle≈{kaggle_sec:.2f}s  penalty={penalty:.1f}  '
                  f'expected≈{expected:.1f}')

    # Phase 4: Rank
    print()
    print('=' * 70)
    print('PHASE 4: TOP 15 by expected Kaggle score')
    print('=' * 70)
    sorted_results = sorted(results, key=lambda r: -r['expected_kaggle_score'])

    json.dump(results, open(SPEED_DIR / 'speed_acc_grid.json', 'w'), indent=2, default=str)

    # Markdown
    lines = [
        '# Speed × Accuracy Grid',
        '',
        f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}',
        '',
        f'**Kaggle scaling factor**: local_sec × {KAGGLE_SCALE} ≈ kaggle_sec '
        '(calibrated from v10: local 0.82s → Kaggle 5.45s)',
        '',
        f'**Score formula (TA rule)**: max(0, val_f1 - max(0, (kaggle_sec - 1) × 2.5))',
        '',
        f'⚠️ val_f1 is **clean val** F1 — actual hidden score typically -5~15pt below.',
        '',
        '## TOP 25 by expected Kaggle score',
        '',
        '| rank | model | input | config | val_f1 | local_sec | kaggle_sec | penalty | expected_score |',
        '|------|-------|-------|--------|--------|-----------|------------|---------|----------------|',
    ]
    for i, r in enumerate(sorted_results[:25], 1):
        cfg = f"t{r['threads']}_b{r['batch']}_{r['provider'].lower()}"
        lines.append(
            f"| {i} | {r['model']} | {r['input_size']} | {cfg} | "
            f"{r['val_f1']:.2f} | {r['local_pipeline_sec']:.3f} | "
            f"{r['kaggle_sec_est']:.2f} | {r['penalty_est']:.2f} | "
            f"**{r['expected_kaggle_score']:.2f}** |"
        )

    # also: best config per model
    lines += ['', '## Best config per model', '',
              '| model | best_config | local_sec | kaggle_sec | val_f1 | expected |',
              '|-------|------------|-----------|------------|--------|----------|']
    by_model = {}
    for r in results:
        by_model.setdefault(r['model'], []).append(r)
    for model_label in sorted(by_model.keys()):
        rs = sorted(by_model[model_label], key=lambda r: -r['expected_kaggle_score'])
        best = rs[0]
        cfg = f"t{best['threads']}_b{best['batch']}_{best['provider'].lower()}"
        lines.append(
            f"| {model_label} | {cfg} | {best['local_pipeline_sec']:.3f} | "
            f"{best['kaggle_sec_est']:.2f} | {best['val_f1']:.2f} | "
            f"**{best['expected_kaggle_score']:.2f}** |"
        )

    (SPEED_DIR / 'speed_acc_grid.md').write_text('\n'.join(lines))
    print()
    for ln in lines[lines.index('| rank | model | input | config | val_f1 | local_sec | kaggle_sec | penalty | expected_score |'):lines.index('| rank | model | input | config | val_f1 | local_sec | kaggle_sec | penalty | expected_score |') + 27]:
        print(ln)
    print()
    print(f'Saved: {SPEED_DIR / "speed_acc_grid.md"}')


if __name__ == '__main__':
    main()
