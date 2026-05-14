"""Generate a Kaggle notebook that benchmarks ALL ONNX models in one commit.

Strategy: instead of 1 commit per model (17 commits = ~85 min), put all models
in single dataset + run all in single kernel. Single commit → all timings.

Kernel does:
  1. Install onnxruntime from wheels
  2. Discover *.onnx files in /kaggle/input
  3. Load real test images (180)
  4. For each ONNX:
     - Determine input size from metadata JSON (or sess input shape)
     - Resize once per size, time inference loop
  5. Output results.csv
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/jungwonchun/ml')


def md(t): return nbf.v4.new_markdown_cell(t.lstrip('\n'))
def code(t): return nbf.v4.new_code_cell(t.lstrip('\n'))


import time as _t
TITLE = f"""\
# Multi-model ONNX inference benchmark — Edge AI Challenge

이 노트북은 dataset에 포함된 **모든 .onnx 모델**의 Kaggle CPU 추론 시간을 한 번에 측정한다.
실제 제출이 아닌 **시간 측정용 commit only**.

build_ts = {int(_t.time())}
"""


SETUP = """\
import os, sys, glob, json, time, subprocess, zipfile, shutil
import numpy as np
import pandas as pd
from PIL import Image

IS_KAGGLE = os.path.isdir('/kaggle/input')
print(f'IS_KAGGLE={IS_KAGGLE}')

# === Install onnxruntime from wheels ===
if IS_KAGGLE:
    whl_files = sorted(glob.glob('/kaggle/input/**/*.whl', recursive=True))
    zip_files = sorted(glob.glob('/kaggle/input/**/wheels.zip', recursive=True))
    wheels_dir = '/tmp/wheels'
    os.makedirs(wheels_dir, exist_ok=True)
    if whl_files:
        for w in whl_files:
            dest = os.path.join(wheels_dir, os.path.basename(w))
            if not os.path.exists(dest):
                shutil.copy(w, dest)
        print(f'collected {len(whl_files)} wheels')
    elif zip_files:
        with zipfile.ZipFile(zip_files[0]) as zf:
            zf.extractall(wheels_dir)
        print(f'extracted {zip_files[0]}')
    else:
        raise RuntimeError('No wheels found')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet',
                           '--no-index', '--find-links', wheels_dir, 'onnxruntime'])

import onnxruntime as ort
print(f'onnxruntime {ort.__version__}')
print(f'providers: {ort.get_available_providers()}')
"""


DISCOVER = """\
# === Discover ONNX files + metadata ===
if IS_KAGGLE:
    onnx_files = sorted(glob.glob('/kaggle/input/**/*.onnx', recursive=True))
    meta_files = sorted(glob.glob('/kaggle/input/**/bench_meta.json', recursive=True))
else:
    onnx_files = sorted(glob.glob('/home/jungwonchun/ml/diverse/*.onnx'))
    meta_files = sorted(glob.glob('/home/jungwonchun/ml/_kaggle_weights/bench_meta.json'))

print(f'Found {len(onnx_files)} ONNX files')
for p in onnx_files:
    print(f'  {p}  ({os.path.getsize(p)/1e6:.1f}MB)')

# Metadata: filename → {'input_size': int, 'params_M': float, 'label': str}
meta = {}
if meta_files:
    meta = json.load(open(meta_files[0]))
    print(f'Loaded metadata: {len(meta)} entries')
"""


LOAD_TEST = """\
# === Load 180 real test images ===
if IS_KAGGLE:
    # Real hidden test path on Kaggle
    test_root = None
    for cand in [
        '/kaggle/input/competitions/2026-1-machine-learning-in-prace/test/test/images',
        '/kaggle/input/2026-1-machine-learning-in-prace/test/test/images',
    ]:
        if os.path.isdir(cand):
            test_root = cand
            break
    if test_root is None:
        # fallback: search recursively for test/images
        for root, dirs, files in os.walk('/kaggle/input'):
            if root.endswith('test/images') and len([f for f in files if f.endswith('.jpg')]) > 100:
                test_root = root; break
            if 'test' in root.split('/')[-2:] and len([f for f in files if f.endswith('.jpg')]) > 100:
                test_root = root; break
    print(f'test_root = {test_root}')
    img_paths = sorted([f for f in glob.iglob(f'{test_root}/**/*.jpg', recursive=True)])
else:
    val_root = '/home/jungwonchun/ml/data/competition_dataset/NEU-DET_open/validation/images'
    img_paths = sorted([f for f in glob.iglob(f'{val_root}/**/*.jpg', recursive=True)])

print(f'images: {len(img_paths)}')

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Pre-load PIL images once (reused per input_size)
pil_imgs = [Image.open(p).convert('RGB') for p in img_paths]
print(f'loaded {len(pil_imgs)} PIL images')
"""


RUN_BENCH = """\
# === Per-model benchmark ===
results = []

def normalize_to(pil_imgs, input_size):
    arrs = []
    for img in pil_imgs:
        a = np.asarray(img.resize((input_size, input_size), Image.BILINEAR), dtype=np.float32) / 255.0
        a = (a - IMAGENET_MEAN) / IMAGENET_STD
        arrs.append(a.transpose(2, 0, 1))
    return np.stack(arrs).astype(np.float32)

# Cache normalized arrays per input_size to avoid redoing
batches_by_size = {}

for onnx_path in onnx_files:
    name = os.path.basename(onnx_path).replace('.onnx', '')
    info = meta.get(name, {})

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
    except Exception as e:
        print(f'  {name}: SESSION FAIL {type(e).__name__}: {e}')
        results.append({'model': name, 'error': f'session: {e}'})
        continue

    in_name = sess.get_inputs()[0].name
    shape = sess.get_inputs()[0].shape
    # Determine input size — prefer metadata, fallback to shape, fallback 128
    if 'input_size' in info:
        input_size = info['input_size']
    elif isinstance(shape[2], int) and isinstance(shape[3], int):
        input_size = shape[2]
    else:
        input_size = 128

    # Prepare batches for this input_size (cache)
    if input_size not in batches_by_size:
        full = normalize_to(pil_imgs, input_size)  # [180,3,H,W]
        batches = []
        for i in range(0, len(full), 32):
            batches.append(full[i:i+32])
        batches_by_size[input_size] = batches
    batches = batches_by_size[input_size]

    # Warmup
    try:
        _ = sess.run(None, {in_name: batches[0]})
        _ = sess.run(None, {in_name: batches[0]})
    except Exception as e:
        print(f'  {name}: WARMUP FAIL {type(e).__name__}: {e}')
        results.append({'model': name, 'error': f'warmup: {e}', 'input_size': input_size})
        continue

    # Time over 180-image loop (best of 3)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        for b in batches:
            _ = sess.run(None, {in_name: b})
        times.append(time.perf_counter() - t0)
    best_t = min(times)
    median_t = sorted(times)[1]

    results.append({
        'model': name,
        'input_size': input_size,
        'onnx_size_mb': os.path.getsize(onnx_path) / 1e6,
        'time_best': best_t,
        'time_median': median_t,
        'ms_per_img': best_t / 180 * 1000,
        'params_M': info.get('params_M', None),
        'val_f1_local': info.get('val_f1', None),
        'kaggle_hidden_f1_known': info.get('hidden_f1', None),
    })
    print(f'  {name}: input={input_size} time_best={best_t:.3f}s ({best_t/180*1000:.2f} ms/img)')

df = pd.DataFrame(results).sort_values('time_best', na_position='last')
print()
print(df.to_string(index=False))

df.to_csv('/kaggle/working/bench_results.csv' if IS_KAGGLE else '/tmp/bench_results.csv', index=False)
print('\\nSaved bench_results.csv')

# Also save a dummy submission so notebook is valid for "Save Version"
sub = pd.DataFrame({'Id': [os.path.basename(p) for p in img_paths],
                    'Expected': [0]*len(img_paths)})
sub_path = '/kaggle/working/submission.csv' if IS_KAGGLE else '/tmp/submission.csv'
sub.to_csv(sub_path, index=False)
print(f'Saved dummy submission.csv ({len(sub)} rows)')
"""


def build():
    nb = nbf.v4.new_notebook()
    nb.cells = [md(TITLE), code(SETUP), code(DISCOVER), code(LOAD_TEST), code(RUN_BENCH)]
    nb.metadata = {
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
        'language_info': {'name': 'python', 'version': '3.10'},
    }
    out = ROOT / 'bench_all_models.ipynb'
    nbf.write(nb, str(out))
    print(f'wrote {out}')


if __name__ == '__main__':
    build()
