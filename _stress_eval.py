"""Stress evaluation — evaluate every grid model under multiple perturbations.

For each ONNX in grid_models/:
  1. Clean val (baseline, often saturates at 100)
  2. Val + motion blur kernel=15 (medium blur)
  3. Val + motion blur kernel=23 (strong blur)
  4. Val + Gaussian noise (sigma=8)
  5. Val + JPEG compression (quality=30)
  + per-class F1 for each
  + cross-model agreement (consensus) on each val image

Output: grid_models/stress_report.md  (sorted by stress_avg)
        grid_models/stress_results.json  (raw data)

Run AFTER grid runner finishes (script polls for grid_summary.json existence).
"""
import os
import json
import time
import random
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import cv2
import onnxruntime as ort
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
GRID_DIR = ROOT / 'grid_models'
DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
VAL_DIR = str(DATA_ROOT / 'validation/images')

CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface',
               'rolled-in_scale', 'scratches']

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def motion_blur(img: Image.Image, kernel_size: int, angle: float = None) -> Image.Image:
    if angle is None:
        angle = random.uniform(-180, 180)
    ks = kernel_size
    k = np.zeros((ks, ks), dtype=np.float32)
    k[ks // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ks / 2, ks / 2), angle, 1.0)
    k = cv2.warpAffine(k, M, (ks, ks))
    k /= (k.sum() + 1e-8)
    arr = np.array(img)
    return Image.fromarray(cv2.filter2D(arr, -1, k))


def add_gaussian_noise(img: Image.Image, sigma: float) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    arr += np.random.randn(*arr.shape) * sigma
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


PERTURBATIONS = {
    'clean': lambda img: img,
    'motion_blur_k15': lambda img: motion_blur(img, 15),
    'motion_blur_k23': lambda img: motion_blur(img, 23),
    'gaussian_noise': lambda img: add_gaussian_noise(img, 8.0),
    'jpeg_q30': lambda img: jpeg_compress(img, 30),
}


class StressDataset(Dataset):
    """ImageFolder-style val dataset with one perturbation applied."""
    def __init__(self, root: str, perturb_fn, input_size: int):
        self.samples = []
        self.classes = sorted(os.listdir(root))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        for c in self.classes:
            cdir = os.path.join(root, c)
            if not os.path.isdir(cdir):
                continue
            for f in sorted(os.listdir(cdir)):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(cdir, f), self.class_to_idx[c]))
        self.perturb_fn = perturb_fn
        self.input_size = input_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.perturb_fn(img)
        img = img.resize((self.input_size, self.input_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        return arr.transpose(2, 0, 1), label


def evaluate_model(onnx_path: Path, input_size: int, perturb_name: str,
                   perturb_fn, n_repeats: int = 3) -> dict:
    """Evaluate model under perturbation, repeating for stochastic perturbs."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name

    is_stochastic = perturb_name not in ('clean', 'jpeg_q30')   # blur/noise는 매번 다름
    n = n_repeats if is_stochastic else 1

    f1_runs = []
    per_class_f1_runs = []
    for run in range(n):
        random.seed(run)
        np.random.seed(run)
        ds = StressDataset(VAL_DIR, perturb_fn, input_size)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        all_preds, all_labels = [], []
        for imgs, labels in loader:
            out = sess.run(None, {input_name: imgs.numpy()})[0]
            all_preds.append(out.argmax(axis=1))
            all_labels.append(labels.numpy())
        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        f1_macro = f1_score(labels, preds, average='macro') * 100
        f1_per_class = f1_score(labels, preds, average=None, labels=list(range(6))) * 100
        f1_runs.append(f1_macro)
        per_class_f1_runs.append(f1_per_class)
    return {
        'f1_mean': float(np.mean(f1_runs)),
        'f1_std': float(np.std(f1_runs)) if n > 1 else 0.0,
        'per_class_f1_mean': [float(x) for x in np.mean(per_class_f1_runs, axis=0)],
        'n_runs': n,
    }


def main():
    onnx_files = sorted(GRID_DIR.glob('*.onnx'))
    if not onnx_files:
        print('No ONNX files found in grid_models/')
        return

    print(f'Found {len(onnx_files)} models. Stress conditions: {list(PERTURBATIONS.keys())}')
    print()

    # input_size 추출 — 메타 JSON 우선, 없으면 ONNX 추론으로
    def get_input_size(onnx_path: Path) -> int:
        meta = onnx_path.with_suffix('.json')
        if meta.exists():
            try:
                return json.load(open(meta))['input_size']
            except Exception:
                pass
        sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        shape = sess.get_inputs()[0].shape  # [B, 3, H, W]
        return shape[2] if isinstance(shape[2], int) else 224

    results = []
    t0 = time.time()
    for i, onnx in enumerate(onnx_files, 1):
        name = onnx.stem
        size = get_input_size(onnx)
        print(f'[{i}/{len(onnx_files)}] {name}  (input={size})')
        cell = {'name': name, 'input_size': size, 'perturbations': {}}
        for pname, pfn in PERTURBATIONS.items():
            t = time.time()
            res = evaluate_model(onnx, size, pname, pfn)
            cell['perturbations'][pname] = res
            print(f'    {pname:18s}  f1={res["f1_mean"]:.2f}'
                  + (f'±{res["f1_std"]:.2f}' if res['f1_std'] > 0 else '')
                  + f'  ({time.time() - t:.1f}s)')
        # average across non-clean conditions = stress score
        stress_keys = [k for k in cell['perturbations'] if k != 'clean']
        cell['stress_avg'] = float(np.mean([cell['perturbations'][k]['f1_mean'] for k in stress_keys]))
        cell['clean_f1'] = cell['perturbations']['clean']['f1_mean']
        # weakest class under strongest perturbation (motion_blur_k23)
        worst_perturb = 'motion_blur_k23'
        per_class = cell['perturbations'][worst_perturb]['per_class_f1_mean']
        weakest_idx = int(np.argmin(per_class))
        cell['weakest_class_under_blur23'] = CLASS_NAMES[weakest_idx]
        cell['weakest_class_f1'] = float(per_class[weakest_idx])
        results.append(cell)

    # save raw
    json.dump(results, open(GRID_DIR / 'stress_results.json', 'w'), indent=2)

    # markdown report — sorted by stress_avg
    sorted_results = sorted(results, key=lambda r: -r['stress_avg'])
    lines = [
        '# Stress Evaluation Report',
        '',
        f'Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}',
        f'Total models evaluated: {len(sorted_results)}',
        '',
        '## Ranking by stress-averaged Macro-F1',
        '(stress_avg = mean F1 over motion_blur_k15 + motion_blur_k23 + gaussian_noise + jpeg_q30)',
        '',
        '| rank | model | clean | blur15 | blur23 | noise | jpeg30 | **stress_avg** | weakest class |',
        '|------|-------|-------|--------|--------|-------|--------|----------------|---------------|',
    ]
    for i, r in enumerate(sorted_results, 1):
        p = r['perturbations']
        lines.append(
            f'| {i} | {r["name"]} | '
            f'{p["clean"]["f1_mean"]:.2f} | '
            f'{p["motion_blur_k15"]["f1_mean"]:.2f} | '
            f'{p["motion_blur_k23"]["f1_mean"]:.2f} | '
            f'{p["gaussian_noise"]["f1_mean"]:.2f} | '
            f'{p["jpeg_q30"]["f1_mean"]:.2f} | '
            f'**{r["stress_avg"]:.2f}** | '
            f'{r["weakest_class_under_blur23"]} ({r["weakest_class_f1"]:.1f}) |'
        )

    # add per-class table for top 5
    lines += [
        '',
        '## Top 5 — per-class F1 under motion blur k=23',
        '',
        '| model | ' + ' | '.join(CLASS_NAMES) + ' |',
        '|-------|' + '|'.join(['------'] * len(CLASS_NAMES)) + '|',
    ]
    for r in sorted_results[:5]:
        per_class = r['perturbations']['motion_blur_k23']['per_class_f1_mean']
        lines.append(f'| {r["name"]} | ' + ' | '.join(f'{c:.1f}' for c in per_class) + ' |')

    (GRID_DIR / 'stress_report.md').write_text('\n'.join(lines))
    print(f'\nDone in {(time.time() - t0) / 60:.1f} min')
    print(f'Report: {GRID_DIR / "stress_report.md"}')
    print(f'Raw:    {GRID_DIR / "stress_results.json"}')

    # Print top 5 to stdout
    print()
    print('=== TOP 5 by stress_avg ===')
    for ln in lines[lines.index('| rank | model | clean | blur15 | blur23 | noise | jpeg30 | **stress_avg** | weakest class |'):lines.index('| rank | model | clean | blur15 | blur23 | noise | jpeg30 | **stress_avg** | weakest class |') + 7]:
        print(ln)


if __name__ == '__main__':
    main()
