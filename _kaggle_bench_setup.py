"""Collect all ONNX models + metadata, push to Kaggle, commit bench kernel.

Run this AFTER training finishes. It:
  1. Collects ONNX files from diverse/, ta_experiments/, strong_students/, mega_kd/
  2. Reads existing JSON metadata (params, val_f1, input_size)
  3. Adds known hidden_f1 from submission history
  4. Copies all ONNXs + bench_meta.json + wheels into _kaggle_bench/
  5. Pushes dataset (new version)
  6. Pushes bench kernel
  7. Waits for commit
  8. Fetches bench_results.csv
"""
import os
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path('/home/jungwonchun/ml')
STAGE = ROOT / '_kaggle_bench'
STAGE.mkdir(exist_ok=True)

# Known hidden F1 from past submissions
HIDDEN_F1 = {
    'aug_neudet_paper': 0.9723,         # v25 T12_128
    't8d_neudet_paper': 0.9554,         # v26 T8d_128
    'sa12_96':         0.9448,          # v31 SA12_96
    'best_student':    0.9392,          # v20 T12_128 mega-KD
}

# Sources: (dir, label-prefix, force_input_size_if_missing)
SOURCES = [
    (ROOT / 'diverse',           '',     None),
    (ROOT / 'ta_experiments',    '',     None),
    (ROOT / 'strong_students',   '',     None),
    (ROOT / 'mega_kd',           'v20_', None),
]


def find_onnx_meta():
    """Returns list of {onnx_src, label, input_size, params_M, val_f1, hidden_f1}."""
    items = []
    for src_dir, prefix, default_input in SOURCES:
        if not src_dir.exists():
            continue
        for onnx in sorted(src_dir.glob('*.onnx')):
            label = prefix + onnx.stem
            # Try to read sibling JSON
            sibling_json = onnx.with_suffix('.json')
            info = {}
            if sibling_json.exists():
                try:
                    info = json.load(open(sibling_json))
                except Exception:
                    pass
            # Heuristic input_size guesses
            input_size = info.get('input_size') or info.get('input') or default_input
            if not input_size:
                # Guess from name
                if '_96' in onnx.stem: input_size = 96
                elif '_128' in onnx.stem: input_size = 128
                elif '_224' in onnx.stem: input_size = 224
                else: input_size = 128  # default
            params = info.get('params_M')
            val_f1 = info.get('val_f1') or info.get('val_macro_f1') or info.get('soup_val_f1')
            hidden = HIDDEN_F1.get(onnx.stem)
            items.append({
                'onnx_src': str(onnx),
                'label': label,
                'input_size': int(input_size),
                'params_M': float(params) if params else None,
                'val_f1': float(val_f1) if val_f1 else None,
                'hidden_f1': hidden,
                'onnx_size_mb': onnx.stat().st_size / 1e6,
            })
    return items


def prepare_stage(items):
    """Copy all ONNX to STAGE, write bench_meta.json, copy wheels."""
    # Clear stage
    for f in STAGE.iterdir():
        if f.is_file() and (f.suffix == '.onnx' or f.name == 'bench_meta.json'):
            f.unlink()

    meta_dict = {}
    for it in items:
        dest = STAGE / f'{it["label"]}.onnx'
        if Path(it['onnx_src']).resolve() != dest.resolve():
            shutil.copy(it['onnx_src'], dest)
        meta_dict[it['label']] = {
            'input_size': it['input_size'],
            'params_M': it['params_M'],
            'val_f1': it['val_f1'],
            'hidden_f1': it['hidden_f1'],
        }

    json.dump(meta_dict, open(STAGE / 'bench_meta.json', 'w'), indent=2)

    # Copy wheels from existing _kaggle_weights/wheels (or zip)
    src_wheels = ROOT / '_kaggle_weights/wheels'
    dest_wheels = STAGE / 'wheels'
    if src_wheels.exists():
        if dest_wheels.exists():
            shutil.rmtree(dest_wheels)
        shutil.copytree(src_wheels, dest_wheels)

    # Dataset metadata
    ds_meta = {
        'title': 'NEU-DET ONNX Benchmark Bundle',
        'id': 'jungwonchun/neudet-bench-onnx',
        'licenses': [{'name': 'CC0-1.0'}],
    }
    json.dump(ds_meta, open(STAGE / 'dataset-metadata.json', 'w'), indent=2)

    print(f'Stage prepared with {len(items)} ONNX files:')
    for it in items:
        print(f'  {it["label"]:30}  input={it["input_size"]:3}  '
              f'size={it["onnx_size_mb"]:5.1f}MB  '
              f'val={it["val_f1"] if it["val_f1"] else "??"}  '
              f'hidden={it["hidden_f1"] if it["hidden_f1"] else "??"}')


def push_dataset(create=False):
    cmd = ['/home/jungwonchun/miniforge3/envs/ml-edge/bin/kaggle', 'datasets']
    if create:
        cmd += ['create', '-p', str(STAGE), '--dir-mode', 'zip']
    else:
        cmd += ['version', '-m', f'bench v{int(time.time())}', '-p', str(STAGE),
                '--dir-mode', 'zip']
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-500:] if r.stdout else '')
    if r.returncode != 0:
        print(f'STDERR: {r.stderr[-500:]}')
    return r.returncode == 0


def wait_dataset_ready():
    cmd = ['/home/jungwonchun/miniforge3/envs/ml-edge/bin/kaggle', 'datasets', 'status',
           'jungwonchun/neudet-bench-onnx']
    for _ in range(60):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if 'ready' in r.stdout.lower():
            print('dataset READY')
            return True
        time.sleep(5)
    print('dataset not ready within timeout')
    return False


def main():
    items = find_onnx_meta()
    if not items:
        print('No ONNX found')
        return
    prepare_stage(items)
    print('\nStage ready at:', STAGE)
    print('Run manually:')
    print(f'  kaggle datasets create -p {STAGE} --dir-mode zip   # first time only')
    print(f'  kaggle datasets version -m "bench" -p {STAGE} --dir-mode zip   # subsequent')


if __name__ == '__main__':
    main()
