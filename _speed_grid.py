"""Speed grid search on v10 ONNX — find fastest configuration WITHOUT retraining.

Tests combinations of:
  - batch size: [32, 64, 90, 180]
  - intra_op_num_threads: [1, 2, 4, 8]
  - graph optimization level: [DISABLE_ALL, BASIC, EXTENDED, ALL]
  - ORT format conversion (separate test)
  - OpenVINO EP if available

Outputs ranked table (fastest first) for full 180-image inference + preprocess.
Note: local CPU (Ryzen 9 9950X) is ~7-8x faster than Kaggle CPU. Use relative
ranking, then verify top configs on Kaggle via benchmark kernel.
"""
import os
import time
import json
from pathlib import Path
import itertools

import numpy as np
from PIL import Image
import onnx
import onnxruntime as ort
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = Path('/home/jungwonchun/ml')
ONNX_PATH = ROOT / 'best_fastvit_t12_fp32.onnx'   # v10
TEST_DIR = ROOT / 'data/test/test/images'
INPUT_SIZE = 192
N_RUNS = 3
WARMUP_RUNS = 2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_pil(path: str) -> np.ndarray:
    img = Image.open(path).convert('RGB').resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)


def preprocess_cv2(path: str) -> np.ndarray:
    import cv2
    img = cv2.imread(path)  # BGR
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    arr = img.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)


def make_session(onnx_path: str, intra_threads: int, inter_threads: int = 1,
                 graph_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                 providers=('CPUExecutionProvider',)):
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = inter_threads
    so.graph_optimization_level = graph_level
    return ort.InferenceSession(str(onnx_path), so, providers=list(providers))


def get_test_files():
    files = sorted([
        os.path.join(TEST_DIR, f)
        for f in os.listdir(TEST_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])
    return files


def bench_pipeline(sess, files, batch, preproc_fn=preprocess_pil) -> float:
    """Full pipeline: preprocess + batch + forward, repeated."""
    input_name = sess.get_inputs()[0].name
    runs = []
    # Warmup
    for _ in range(WARMUP_RUNS):
        for i in range(0, len(files), batch):
            arrs = [preproc_fn(f) for f in files[i:i + batch]]
            inp = np.stack(arrs, axis=0)
            _ = sess.run(None, {input_name: inp})
    # Real measurement
    for _ in range(N_RUNS):
        t = time.perf_counter()
        for i in range(0, len(files), batch):
            arrs = [preproc_fn(f) for f in files[i:i + batch]]
            inp = np.stack(arrs, axis=0)
            _ = sess.run(None, {input_name: inp})
        runs.append(time.perf_counter() - t)
    return min(runs)


def bench_inference_only(sess, batch) -> float:
    """Just the forward pass time, with pre-baked random input."""
    input_name = sess.get_inputs()[0].name
    n_full_batches = (180 + batch - 1) // batch
    inputs = [
        np.zeros((min(batch, 180 - i * batch), 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        for i in range(n_full_batches)
    ]
    # warmup
    for _ in range(WARMUP_RUNS):
        for inp in inputs:
            _ = sess.run(None, {input_name: inp})
    runs = []
    for _ in range(N_RUNS):
        t = time.perf_counter()
        for inp in inputs:
            _ = sess.run(None, {input_name: inp})
        runs.append(time.perf_counter() - t)
    return min(runs)


def main():
    files = get_test_files()
    print(f'ONNX: {ONNX_PATH}  ({ONNX_PATH.stat().st_size / 1e6:.1f}MB)')
    print(f'Test files: {len(files)}')
    print(f'Available providers: {ort.get_available_providers()}')
    print()

    # Define grid
    OPT_LEVELS = {
        'DISABLE_ALL': ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        'BASIC': ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        'EXTENDED': ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        'ALL': ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }

    # Main grid: batch x threads (with optimization=ALL)
    BATCHES = [32, 64, 90, 180]
    THREADS = [1, 2, 4, 8]

    results = []

    print('=' * 70)
    print('GRID 1: batch × threads (graph_opt=ALL, preproc=PIL)')
    print('=' * 70)
    for batch in BATCHES:
        for threads in THREADS:
            sess = make_session(ONNX_PATH, threads, 1, OPT_LEVELS['ALL'])
            t_pipeline = bench_pipeline(sess, files, batch, preprocess_pil)
            t_inference = bench_inference_only(sess, batch)
            results.append({
                'group': 'main',
                'batch': batch,
                'threads': threads,
                'opt': 'ALL',
                'preproc': 'PIL',
                'pipeline_sec': t_pipeline,
                'inference_only_sec': t_inference,
            })
            print(f'  batch={batch:3d}  threads={threads}  pipeline={t_pipeline:.3f}s  '
                  f'inference_only={t_inference:.3f}s  '
                  f'preproc_overhead={t_pipeline - t_inference:.3f}s')

    print()
    print('=' * 70)
    print('GRID 2: graph optimization levels (batch=180, threads=2)')
    print('=' * 70)
    for opt_name, opt_level in OPT_LEVELS.items():
        sess = make_session(ONNX_PATH, 2, 1, opt_level)
        t = bench_pipeline(sess, files, 180, preprocess_pil)
        results.append({
            'group': 'opt_level',
            'batch': 180,
            'threads': 2,
            'opt': opt_name,
            'preproc': 'PIL',
            'pipeline_sec': t,
        })
        print(f'  graph_opt={opt_name:12s}  pipeline={t:.3f}s')

    print()
    print('=' * 70)
    print('GRID 3: cv2 vs PIL preprocessing (batch=180, threads=2)')
    print('=' * 70)
    sess = make_session(ONNX_PATH, 2, 1, OPT_LEVELS['ALL'])
    t_pil = bench_pipeline(sess, files, 180, preprocess_pil)
    t_cv2 = bench_pipeline(sess, files, 180, preprocess_cv2)
    print(f'  PIL: {t_pil:.3f}s')
    print(f'  cv2: {t_cv2:.3f}s  (Δ = {t_pil - t_cv2:+.3f}s)')
    results.extend([
        {'group': 'preproc', 'batch': 180, 'threads': 2, 'opt': 'ALL', 'preproc': 'PIL', 'pipeline_sec': t_pil},
        {'group': 'preproc', 'batch': 180, 'threads': 2, 'opt': 'ALL', 'preproc': 'cv2', 'pipeline_sec': t_cv2},
    ])

    print()
    print('=' * 70)
    print('GRID 4: ORT format (.ort) conversion')
    print('=' * 70)
    try:
        from onnxruntime.tools import convert_onnx_models_to_ort
    except ImportError:
        print('  skip: onnxruntime.tools not available')
    else:
        ort_path = ONNX_PATH.with_suffix('.ort')
        if not ort_path.exists():
            from onnxruntime.tools.convert_onnx_models_to_ort import convert_onnx_models_to_ort as _convert
            try:
                _convert(ONNX_PATH.parent, optimization_style=None)
                # convert function may produce .ort in same dir
            except Exception as e:
                print(f'  conversion failed: {e}')
        # ORT format session test (sometimes works directly with regular session)
        if ort_path.exists():
            sess = make_session(ort_path, 2, 1, OPT_LEVELS['ALL'])
            t = bench_pipeline(sess, files, 180, preprocess_pil)
            print(f'  .ort file: {t:.3f}s')
            results.append({'group': 'ort_format', 'batch': 180, 'threads': 2, 'opt': 'ALL',
                            'preproc': 'PIL', 'pipeline_sec': t, 'note': 'ort_format'})
        else:
            print('  no .ort produced')

    print()
    print('=' * 70)
    print('GRID 5: OpenVINO EP (if available)')
    print('=' * 70)
    if 'OpenVINOExecutionProvider' in ort.get_available_providers():
        sess = make_session(ONNX_PATH, 2, 1, OPT_LEVELS['ALL'],
                            providers=('OpenVINOExecutionProvider', 'CPUExecutionProvider'))
        t = bench_pipeline(sess, files, 180, preprocess_pil)
        print(f'  OpenVINO: {t:.3f}s')
        results.append({'group': 'openvino', 'batch': 180, 'threads': 2, 'opt': 'ALL',
                        'preproc': 'PIL', 'pipeline_sec': t, 'note': 'openvino'})
    else:
        print('  OpenVINO EP not available locally')

    # Sort by pipeline time
    print()
    print('=' * 70)
    print('FINAL RANKING — sorted by pipeline time (preprocess + inference)')
    print('=' * 70)
    results_sorted = sorted(results, key=lambda r: r['pipeline_sec'])
    print(f'{"rank":>4} {"group":>10} {"batch":>5} {"thr":>4} {"opt":>12} {"preproc":>7} {"pipeline":>10} {"note":>15}')
    for i, r in enumerate(results_sorted, 1):
        print(f'{i:4d} {r["group"]:>10s} {r["batch"]:>5} {r["threads"]:>4} '
              f'{r["opt"]:>12} {r["preproc"]:>7} {r["pipeline_sec"]:>9.3f}s '
              f'{r.get("note", ""):>15}')

    json.dump(results, open(ROOT / 'speed_grid_results.json', 'w'), indent=2)
    print(f'\nSaved: {ROOT / "speed_grid_results.json"}')

    # Best 3 summary
    print('\n=== TOP 3 (local) ===')
    for r in results_sorted[:3]:
        print(f'  pipeline={r["pipeline_sec"]:.3f}s | batch={r["batch"]} threads={r["threads"]} '
              f'opt={r["opt"]} preproc={r["preproc"]} {r.get("note", "")}')


if __name__ == '__main__':
    main()
