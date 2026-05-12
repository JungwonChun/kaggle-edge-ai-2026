"""Try multiple INT8 quantization configurations to find one that preserves accuracy."""
import time
import numpy as np
from pathlib import Path

import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, quantize_dynamic, CalibrationDataReader,
    QuantType, QuantFormat
)
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
ONNX_FP32 = ROOT / 'best_fastvit_t12_fp32.onnx'
DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = DATA_ROOT / 'train/images'
VAL_DIR = DATA_ROOT / 'validation/images'

INPUT_SIZE = 192
N_CALIB = 200
N_TEST_IMGS = 180

eval_tf = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class CalibReader(CalibrationDataReader):
    def __init__(self, n: int):
        ds = datasets.ImageFolder(str(TRAIN_DIR), transform=eval_tf)
        idx = np.random.RandomState(0).permutation(len(ds))[:n]
        self.batches = [{'input': ds[int(i)][0].unsqueeze(0).numpy()} for i in idx]
        self.it = iter(self.batches)

    def get_next(self):
        return next(self.it, None)


def bench(onnx_path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    inputs = [np.zeros((min(32, N_TEST_IMGS - i * 32), 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
              for i in range(6)]
    _ = sess.run(None, {'input': inputs[0]})
    _ = sess.run(None, {'input': inputs[0]})
    times = []
    for _ in range(3):
        t = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        times.append(time.perf_counter() - t)
    return min(times)


def eval_f1(onnx_path):
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    ds = datasets.ImageFolder(str(VAL_DIR), transform=eval_tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    preds, labels = [], []
    for x, y in loader:
        out = sess.run(None, {'input': x.numpy()})[0]
        preds.append(out.argmax(axis=1)); labels.append(y.numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


configs = [
    # (name, kwargs)
    ('static QDQ per-channel I8/U8', dict(
        quant_format=QuantFormat.QDQ, per_channel=True,
        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)),
    ('static QDQ per-tensor I8/U8', dict(
        quant_format=QuantFormat.QDQ, per_channel=False,
        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)),
    ('static QOperator per-channel I8/U8', dict(
        quant_format=QuantFormat.QOperator, per_channel=True,
        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)),
    ('static QDQ per-channel U8/U8', dict(
        quant_format=QuantFormat.QDQ, per_channel=True,
        weight_type=QuantType.QUInt8, activation_type=QuantType.QUInt8)),
]

results = []

# baseline
fp32_t = bench(ONNX_FP32)
fp32_f1 = eval_f1(ONNX_FP32)
print(f"\nFP32 baseline:  {fp32_t*1000:.1f} ms total | val_f1={fp32_f1:.2f}\n")
results.append(('FP32 baseline', fp32_t, fp32_f1))

for name, kw in configs:
    out = ROOT / f'_q_static_{abs(hash(name))%10000}.onnx'
    try:
        quantize_static(str(ONNX_FP32), str(out),
                        calibration_data_reader=CalibReader(N_CALIB), **kw)
        t = bench(out); f1 = eval_f1(out)
        print(f"{name}: {t*1000:.1f} ms | val_f1={f1:.2f}")
        results.append((name, t, f1))
        out.unlink()
    except Exception as e:
        print(f"{name}: FAILED — {e}")

# dynamic quantization (weights only, no calibration)
out = ROOT / '_q_dynamic.onnx'
try:
    quantize_dynamic(str(ONNX_FP32), str(out), weight_type=QuantType.QInt8)
    t = bench(out); f1 = eval_f1(out)
    print(f"\ndynamic QInt8: {t*1000:.1f} ms | val_f1={f1:.2f}")
    results.append(('dynamic QInt8', t, f1))
    out.unlink()
except Exception as e:
    print(f"\ndynamic QInt8: FAILED — {e}")

print('\n=== summary ===')
print(f"{'config':<45} {'total_ms':>10} {'ms/img':>8} {'val_f1':>8} {'penalty':>8} {'score':>8}")
for name, t, f1 in results:
    pen = max(0.0, (t - 1.0) * 2.5)
    score = max(0.0, f1 - pen)
    print(f"{name:<45} {t*1000:>10.1f} {t*1000/180:>8.2f} {f1:>8.2f} {pen:>8.2f} {score:>8.2f}")
