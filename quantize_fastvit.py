"""ONNX export + INT8 static quantization for FastViT-T12.

Pipeline:
  1. Load fine-tuned FastViT checkpoint and reparameterize.
  2. Export to ONNX (fp32, opset 17).
  3. Static INT8 quantization with calibration on a subset of train images.
  4. Benchmark on CPU (PyTorch fp32 / ONNX fp32 / ONNX INT8) at 180-image scale.
  5. Verify val Macro-F1 preserved on quantized model.
"""
import os
import time
import random
import numpy as np
from pathlib import Path

import torch
import timm
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
CKPT = ROOT / 'best_fastvit_t12.pth'
DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = DATA_ROOT / 'train/images'
VAL_DIR = DATA_ROOT / 'validation/images'

ONNX_FP32 = ROOT / 'best_fastvit_t12_fp32.onnx'
ONNX_PRE = ROOT / 'best_fastvit_t12_pre.onnx'
ONNX_INT8 = ROOT / 'best_fastvit_t12_int8.onnx'

INPUT_SIZE = 192
N_CALIB = 200          # calibration sample count
N_BENCH_RUNS = 3       # repeat benchmarks
N_TEST_IMGS = 180      # competition test set size

torch.set_num_threads(2)
random.seed(0); np.random.seed(0); torch.manual_seed(0)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
eval_tf = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_model() -> torch.nn.Module:
    ckpt = torch.load(CKPT, map_location='cpu')
    model = timm.create_model(ckpt['model_name'], pretrained=False, num_classes=len(ckpt['class_names']))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    # reparameterize
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    print(f'loaded + reparameterized {n} submodules  (val_macro_f1={ckpt["val_macro_f1"]:.2f})')
    return model, ckpt


def export_onnx(model, path: Path):
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    # Use legacy exporter (dynamo=False) for max compatibility with ORT quantization
    with torch.inference_mode():
        torch.onnx.export(
            model, dummy, str(path),
            input_names=['input'], output_names=['logits'],
            dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(path))
    print(f'exported {path}  ({path.stat().st_size / 1e6:.1f} MB)')


class CalibReader(CalibrationDataReader):
    def __init__(self, train_dir: Path, n: int):
        ds = datasets.ImageFolder(str(train_dir), transform=eval_tf)
        idx = np.random.permutation(len(ds))[:n]
        # Pre-load tensors
        self.batches = []
        for i in idx:
            x, _ = ds[int(i)]
            self.batches.append({'input': x.unsqueeze(0).numpy()})
        self.it = iter(self.batches)
        print(f'calibration dataset: {len(self.batches)} samples')

    def get_next(self):
        return next(self.it, None)


def benchmark_pt(model, batch_size=32):
    """PyTorch CPU latency for 180 images."""
    n_batches = (N_TEST_IMGS + batch_size - 1) // batch_size
    x = [torch.zeros(min(batch_size, N_TEST_IMGS - i * batch_size), 3, INPUT_SIZE, INPUT_SIZE)
         for i in range(n_batches)]
    with torch.inference_mode():
        _ = model(x[0])
        _ = model(x[0])  # warmup
        results = []
        for _ in range(N_BENCH_RUNS):
            t = time.perf_counter()
            for b in x:
                _ = model(b)
            results.append(time.perf_counter() - t)
    best = min(results)
    return best, best * 1000 / N_TEST_IMGS


def benchmark_ort(onnx_path, batch_size=32):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_opts, providers=['CPUExecutionProvider'])
    n_batches = (N_TEST_IMGS + batch_size - 1) // batch_size
    inputs = [np.zeros((min(batch_size, N_TEST_IMGS - i * batch_size), 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
              for i in range(n_batches)]
    # warmup
    _ = sess.run(None, {'input': inputs[0]})
    _ = sess.run(None, {'input': inputs[0]})
    results = []
    for _ in range(N_BENCH_RUNS):
        t = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        results.append(time.perf_counter() - t)
    best = min(results)
    return best, best * 1000 / N_TEST_IMGS


def eval_macro_f1_pt(model):
    ds = datasets.ImageFolder(str(VAL_DIR), transform=eval_tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    preds_all, labels_all = [], []
    with torch.inference_mode():
        for x, y in loader:
            out = model(x)
            preds_all.append(out.argmax(dim=1).numpy())
            labels_all.append(y.numpy())
    p = np.concatenate(preds_all); l = np.concatenate(labels_all)
    return f1_score(l, p, average='macro') * 100


def eval_macro_f1_ort(onnx_path):
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    ds = datasets.ImageFolder(str(VAL_DIR), transform=eval_tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    preds_all, labels_all = [], []
    for x, y in loader:
        out = sess.run(None, {'input': x.numpy()})[0]
        preds_all.append(out.argmax(axis=1))
        labels_all.append(y.numpy())
    p = np.concatenate(preds_all); l = np.concatenate(labels_all)
    return f1_score(l, p, average='macro') * 100


def main():
    print('=== load fine-tuned FastViT-T12 ===')
    model, ckpt = load_model()
    print(f'parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')

    print('\n=== ONNX export (fp32) ===')
    export_onnx(model, ONNX_FP32)

    print('\n=== preprocess + static INT8 quantization ===')
    # quant_pre_process simplifies the graph for the quantizer
    quant_pre_process(str(ONNX_FP32), str(ONNX_PRE), skip_symbolic_shape=False)
    calib = CalibReader(TRAIN_DIR, N_CALIB)
    quantize_static(
        model_input=str(ONNX_PRE),
        model_output=str(ONNX_INT8),
        calibration_data_reader=calib,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )
    print(f'quantized: {ONNX_INT8}  ({ONNX_INT8.stat().st_size / 1e6:.1f} MB)')

    print('\n=== benchmarks (180 images, 2 threads) ===')
    pt_t, pt_msi = benchmark_pt(model)
    print(f'PyTorch fp32 (CPU): {pt_t:.3f} s   {pt_msi:.2f} ms/img')
    fp32_t, fp32_msi = benchmark_ort(ONNX_FP32)
    print(f'ONNX fp32       : {fp32_t:.3f} s   {fp32_msi:.2f} ms/img   ({pt_t / fp32_t:.2f}x vs PyTorch)')
    int8_t, int8_msi = benchmark_ort(ONNX_INT8)
    print(f'ONNX INT8       : {int8_t:.3f} s   {int8_msi:.2f} ms/img   ({pt_t / int8_t:.2f}x vs PyTorch)')

    print('\n=== val Macro-F1 preservation ===')
    val_pt = eval_macro_f1_pt(model)
    val_fp32 = eval_macro_f1_ort(ONNX_FP32)
    val_int8 = eval_macro_f1_ort(ONNX_INT8)
    print(f'PyTorch fp32 : {val_pt:.2f}')
    print(f'ONNX fp32    : {val_fp32:.2f}   (Δ {val_fp32 - val_pt:+.2f})')
    print(f'ONNX INT8    : {val_int8:.2f}   (Δ {val_int8 - val_pt:+.2f})')

    pen_pt = max(0.0, (pt_t - 1.0) * 2.5)
    pen_int8 = max(0.0, (int8_t - 1.0) * 2.5)
    print(f'\n=== expected score (TA rule: 1s budget / 2.5 pt/s / 30s DQ) ===')
    print(f'PyTorch fp32 : score = max(0, {val_pt:.2f} - {pen_pt:.2f}) = {max(0, val_pt - pen_pt):.2f}')
    print(f'ONNX INT8    : score = max(0, {val_int8:.2f} - {pen_int8:.2f}) = {max(0, val_int8 - pen_int8):.2f}')


if __name__ == '__main__':
    main()
