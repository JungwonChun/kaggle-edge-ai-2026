"""INT8 quantization of v25 (T12_128 aug_neudet) ONNX.

Two strategies:
  1. Dynamic — weights quantized only, no calibration (easy, smaller speedup)
  2. Static  — full INT8 with calibration data (bigger speedup, slight F1 risk)

Outputs:
  - v25_dyn_int8.onnx
  - v25_static_int8.onnx
Plus a benchmark table: time, val F1 for each.
"""
import os
import time
import json
from pathlib import Path

import numpy as np
from PIL import Image
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_dynamic, quantize_static,
    QuantType, CalibrationDataReader, QuantFormat,
)
from sklearn.metrics import f1_score
from torchvision import datasets, transforms
import torch

ROOT = Path('/home/jungwonchun/ml')
OUT_DIR = ROOT / 'quantized'
OUT_DIR.mkdir(exist_ok=True)
FP32_ONNX = ROOT / "quantized/v25_preprocessed.onnx"

TRAIN_DIR = ROOT / 'data/competition_dataset/NEU-DET_open/train/images'
VAL_DIR = ROOT / 'data/competition_dataset/NEU-DET_open/validation/images'
INPUT_SIZE = 128
N_CALIB = 200

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image_as_input(path):
    img = Image.open(path).convert('RGB').resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


class CalibReader(CalibrationDataReader):
    def __init__(self, paths, input_name='input'):
        self.paths = paths
        self.input_name = input_name
        self.idx = 0
    def get_next(self):
        if self.idx >= len(self.paths):
            return None
        arr = load_image_as_input(self.paths[self.idx])
        self.idx += 1
        return {self.input_name: arr}
    def rewind(self):
        self.idx = 0


def build_calib_paths(n=N_CALIB):
    classes = sorted([d for d in TRAIN_DIR.iterdir() if d.is_dir()])
    per_class = max(1, n // len(classes))
    paths = []
    for c in classes:
        cps = sorted(c.glob('*.jpg'))[:per_class]
        paths.extend([str(p) for p in cps])
    return paths


def build_val_batch():
    """Returns float32 [180,3,H,W] + labels."""
    classes = sorted([d.name for d in VAL_DIR.iterdir() if d.is_dir()])
    cls2idx = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for c in classes:
        for p in sorted((VAL_DIR / c).glob('*.jpg')):
            paths.append(str(p)); labels.append(cls2idx[c])
    arrs = [load_image_as_input(p)[0] for p in paths]
    return np.stack(arrs).astype(np.float32), np.array(labels), classes


def bench(onnx_path, val_batch, val_labels, batch_size=32, n_runs=3):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    in_name = sess.get_inputs()[0].name

    # Warm-up
    _ = sess.run(None, {in_name: val_batch[:batch_size]})
    _ = sess.run(None, {in_name: val_batch[:batch_size]})

    # Time over 180 (mimic Kaggle loop)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        for i in range(0, len(val_batch), batch_size):
            _ = sess.run(None, {in_name: val_batch[i:i+batch_size]})
        times.append(time.perf_counter() - t0)
    local_t = min(times)

    # F1 on val (single pass)
    preds = []
    for i in range(0, len(val_batch), batch_size):
        logits = sess.run(None, {in_name: val_batch[i:i+batch_size]})[0]
        preds.append(logits.argmax(1))
    preds = np.concatenate(preds)
    f1 = f1_score(val_labels, preds, average='macro') * 100

    size_mb = os.path.getsize(onnx_path) / 1e6
    return {'local_180_sec': float(local_t),
            'kaggle_est_sec': float(local_t * 6.65),
            'val_f1': float(f1),
            'onnx_size_mb': float(size_mb)}


def main():
    print(f'Source: {FP32_ONNX}')
    print(f'Output: {OUT_DIR}\n')

    val_batch, val_labels, classes = build_val_batch()
    print(f'Val batch: {val_batch.shape}  classes: {classes}\n')

    # === Baseline fp32 ===
    print('--- Baseline fp32 ---')
    base = bench(FP32_ONNX, val_batch, val_labels)
    print(f'  size={base["onnx_size_mb"]:.1f}MB  local={base["local_180_sec"]:.3f}s  '
          f'kaggle~{base["kaggle_est_sec"]:.2f}s  val_f1={base["val_f1"]:.3f}\n')

    results = {'fp32': base}

    # === Dynamic INT8 ===
    print('--- Dynamic quantization ---')
    dyn_path = OUT_DIR / 'v25_dyn_int8.onnx'
    try:
        t0 = time.time()
        quantize_dynamic(str(FP32_ONNX), str(dyn_path), weight_type=QuantType.QInt8)
        print(f'  quantize_dynamic: {time.time()-t0:.1f}s')
        dyn = bench(dyn_path, val_batch, val_labels)
        print(f'  size={dyn["onnx_size_mb"]:.1f}MB  local={dyn["local_180_sec"]:.3f}s  '
              f'kaggle~{dyn["kaggle_est_sec"]:.2f}s  val_f1={dyn["val_f1"]:.3f}')
        print(f'  Δ_time={dyn["local_180_sec"]-base["local_180_sec"]:+.3f}s  '
              f'Δ_f1={dyn["val_f1"]-base["val_f1"]:+.3f}')
        results['dynamic_int8'] = dyn
    except Exception as e:
        print(f'  FAILED: {type(e).__name__}: {e}')

    # === Static INT8 (QDQ format, with calibration) ===
    print('\n--- Static quantization (QDQ + calibration) ---')
    static_path = OUT_DIR / 'v25_static_int8.onnx'
    try:
        calib_paths = build_calib_paths(N_CALIB)
        print(f'  calibration: {len(calib_paths)} images')
        reader = CalibReader(calib_paths)
        t0 = time.time()
        quantize_static(
            str(FP32_ONNX), str(static_path), reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
        print(f'  quantize_static: {time.time()-t0:.1f}s')
        stat = bench(static_path, val_batch, val_labels)
        print(f'  size={stat["onnx_size_mb"]:.1f}MB  local={stat["local_180_sec"]:.3f}s  '
              f'kaggle~{stat["kaggle_est_sec"]:.2f}s  val_f1={stat["val_f1"]:.3f}')
        print(f'  Δ_time={stat["local_180_sec"]-base["local_180_sec"]:+.3f}s  '
              f'Δ_f1={stat["val_f1"]-base["val_f1"]:+.3f}')
        results['static_int8'] = stat
    except Exception as e:
        print(f'  FAILED: {type(e).__name__}: {e}')
        import traceback; traceback.print_exc()

    # === UInt8 weights variant (sometimes faster on x86) ===
    print('\n--- Static QUInt8 weights ---')
    uint8_path = OUT_DIR / 'v25_static_quint8.onnx'
    try:
        reader = CalibReader(build_calib_paths(N_CALIB))
        t0 = time.time()
        quantize_static(
            str(FP32_ONNX), str(uint8_path), reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
            per_channel=True,
        )
        print(f'  quantize_static (QUInt8): {time.time()-t0:.1f}s')
        u8 = bench(uint8_path, val_batch, val_labels)
        print(f'  size={u8["onnx_size_mb"]:.1f}MB  local={u8["local_180_sec"]:.3f}s  '
              f'kaggle~{u8["kaggle_est_sec"]:.2f}s  val_f1={u8["val_f1"]:.3f}')
        print(f'  Δ_time={u8["local_180_sec"]-base["local_180_sec"]:+.3f}s  '
              f'Δ_f1={u8["val_f1"]-base["val_f1"]:+.3f}')
        results['static_quint8'] = u8
    except Exception as e:
        print(f'  FAILED: {type(e).__name__}: {e}')

    # Save report
    json.dump(results, open(OUT_DIR / 'quantize_report.json', 'w'), indent=2)
    print(f'\n{"=" * 60}')
    print(f'{"variant":>20}  {"size_MB":>8}  {"local_s":>8}  {"kaggle_s":>9}  {"val_f1":>7}')
    for k, r in results.items():
        print(f'{k:>20}  {r["onnx_size_mb"]:>8.1f}  {r["local_180_sec"]:>8.3f}  '
              f'{r["kaggle_est_sec"]:>9.2f}  {r["val_f1"]:>7.2f}')


if __name__ == '__main__':
    main()
