"""Hard stress evaluation — compound perturbations to drop val F1 to ~95 range.

Goal: build a proxy that ranks models like hidden test does.
Validation: known hidden F1 ranking is v25 > v26 > v31 > v20.
If hard-stress F1 ranks them the same, it's a usable proxy.

Then evaluate untested candidates (T12_96, SA12_128, MNv4) + TTA.
"""
import os
import json
import time
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import onnxruntime as ort
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
VAL_DIR = ROOT / 'data/competition_dataset/NEU-DET_open/validation/images'

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Models to evaluate: (label, onnx_path, input_size, known_hidden_F1_or_None)
MODELS = [
    ('v20_T12_128',       'mega_kd/best_student.onnx',                     128, 0.9392),
    ('v25_T12_128',       'ta_experiments/aug_neudet_paper.onnx',          128, 0.9723),
    ('v26_T8d_128',       'ta_experiments/t8d_neudet_paper.onnx',          128, 0.9554),
    ('v30_T12_96',        'ta_experiments/t12_96_neudet.onnx',              96, None),
    ('v31_SA12_96',       'strong_students/sa12_96.onnx',                   96, 0.9448),
    ('SA12_128',          'strong_students/sa12_128.onnx',                 128, None),
    ('MNv4_med_128',      'strong_students/mnv4_med_128.onnx',             128, None),
]


def load_val_images():
    """Returns (paths, labels, class_names). 180 images expected."""
    classes = sorted([d.name for d in VAL_DIR.iterdir() if d.is_dir()])
    cls2idx = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for c in classes:
        for p in sorted((VAL_DIR / c).glob('*.jpg')):
            paths.append(str(p)); labels.append(cls2idx[c])
    return paths, np.array(labels), classes


def perturb(img_np, level):
    """img_np: HWC uint8 RGB. level: 'clean' | 'mild' | 'med' | 'hard'."""
    if level == 'clean':
        return img_np
    rng = np.random.RandomState(hash(level) & 0xffffffff)
    h, w = img_np.shape[:2]
    if level == 'mild':
        # mild motion blur ks=11 + low gaussian noise
        ks = 11
        ang = rng.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32); k[ks//2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), ang, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks)); k /= k.sum() + 1e-8
        out = cv2.filter2D(img_np, -1, k)
        out = np.clip(out.astype(np.float32) + rng.normal(0, 5, out.shape), 0, 255).astype(np.uint8)
        return out
    if level == 'med':
        # blur 19 + noise 10 + jpeg 50
        ks = 19
        ang = rng.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32); k[ks//2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), ang, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks)); k /= k.sum() + 1e-8
        out = cv2.filter2D(img_np, -1, k)
        out = np.clip(out.astype(np.float32) + rng.normal(0, 10, out.shape), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode('.jpg', cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return out
    if level == 'hard':
        # blur 23 + noise 15 + jpeg 30 + brightness shift + small rotation
        ks = 23
        ang = rng.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32); k[ks//2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), ang, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks)); k /= k.sum() + 1e-8
        out = cv2.filter2D(img_np, -1, k)
        out = np.clip(out.astype(np.float32) + rng.normal(0, 15, out.shape), 0, 255).astype(np.uint8)
        # brightness ±40
        delta = rng.uniform(-40, 40)
        out = np.clip(out.astype(np.float32) + delta, 0, 255).astype(np.uint8)
        # small rotation ±12°
        rot = rng.uniform(-12, 12)
        Mrot = cv2.getRotationMatrix2D((w/2, h/2), rot, 1.0)
        out = cv2.warpAffine(out, Mrot, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        # jpeg 30
        ok, enc = cv2.imencode('.jpg', cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 30])
        out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return out
    raise ValueError(level)


def make_batch(paths, labels, input_size, level):
    """Returns float32 [N,3,H,W] normalized, plus labels."""
    arrs = []
    for p in paths:
        img = np.array(Image.open(p).convert('RGB'))
        img = perturb(img, level)
        img = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        arr = img.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arrs.append(arr.transpose(2, 0, 1))
    return np.stack(arrs).astype(np.float32), labels


def softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x); return e / e.sum(axis=axis, keepdims=True)


def predict(sess, batch, tta=False):
    """batch: [N,3,H,W] → probs [N,C]"""
    in_name = sess.get_inputs()[0].name
    logits = sess.run(None, {in_name: batch})[0]
    p = softmax(logits)
    if tta:
        logits_h = sess.run(None, {in_name: batch[:, :, :, ::-1].copy()})[0]
        logits_v = sess.run(None, {in_name: batch[:, :, ::-1, :].copy()})[0]
        logits_hv = sess.run(None, {in_name: batch[:, :, ::-1, ::-1].copy()})[0]
        p = (p + softmax(logits_h) + softmax(logits_v) + softmax(logits_hv)) / 4.0
    return p


def eval_model(onnx_path, input_size, paths, labels, levels):
    """Returns {level: {'notta_f1':..., 'tta_f1':...}}"""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])

    out = {}
    for level in levels:
        batch, y = make_batch(paths, labels, input_size, level)
        p_notta = predict(sess, batch, tta=False)
        p_tta = predict(sess, batch, tta=True)
        f1_n = f1_score(y, p_notta.argmax(1), average='macro') * 100
        f1_t = f1_score(y, p_tta.argmax(1), average='macro') * 100
        out[level] = {'notta_f1': float(f1_n), 'tta_f1': float(f1_t), 'tta_delta': float(f1_t - f1_n)}
    return out


def main():
    paths, labels, classes = load_val_images()
    print(f'val: {len(paths)} images, classes={classes}')

    levels = ['clean', 'mild', 'med', 'hard']
    print(f'levels: {levels}')

    results = []
    for label, rel_path, input_size, hidden_f1 in MODELS:
        onnx = ROOT / rel_path
        if not onnx.exists():
            print(f'  [SKIP] {label} (missing {rel_path})')
            continue
        print(f'\n>>> {label}  (input={input_size}, hidden_F1={hidden_f1})')
        t0 = time.time()
        r = eval_model(onnx, input_size, paths, labels, levels)
        elapsed = time.time() - t0
        for lv in levels:
            print(f'    {lv:>6}: notta={r[lv]["notta_f1"]:6.2f}  tta={r[lv]["tta_f1"]:6.2f}  '
                  f'Δ={r[lv]["tta_delta"]:+5.2f}')
        print(f'    eval time: {elapsed:.1f}s')
        results.append({'name': label, 'input': input_size, 'hidden_f1': hidden_f1, **r})

    # Print ranking tables
    print(f'\n{"=" * 80}')
    print(f'{"model":>18} {"hidden":>7} | clean_n  mild_n  med_n  hard_n |  hard_t  Δhard')
    print('-' * 80)
    for r in results:
        h = f'{r["hidden_f1"]:.4f}' if r['hidden_f1'] is not None else '   -   '
        print(f'{r["name"]:>18} {h:>7} | '
              f'{r["clean"]["notta_f1"]:6.2f}  {r["mild"]["notta_f1"]:6.2f}  '
              f'{r["med"]["notta_f1"]:6.2f}  {r["hard"]["notta_f1"]:6.2f} | '
              f'{r["hard"]["tta_f1"]:6.2f}  {r["hard"]["tta_delta"]:+5.2f}')

    # Correlation check: rank-correlation between hard_notta and hidden_f1 (where known)
    known = [r for r in results if r['hidden_f1'] is not None]
    if len(known) >= 3:
        from scipy.stats import spearmanr, pearsonr
        x = np.array([r['hard']['notta_f1'] for r in known])
        y = np.array([r['hidden_f1'] for r in known])
        rho_s, _ = spearmanr(x, y)
        rho_p, _ = pearsonr(x, y)
        print(f'\nHard-notta vs hidden: Spearman ρ = {rho_s:.3f}   Pearson r = {rho_p:.3f}')
        x2 = np.array([r['med']['notta_f1'] for r in known])
        rho_s2, _ = spearmanr(x2, y)
        print(f'Med-notta  vs hidden: Spearman ρ = {rho_s2:.3f}')

    json.dump(results, open(ROOT / 'cv_eval' / 'hard_stress_results.json', 'w'),
              indent=2, default=str)
    print('\nSaved → cv_eval/hard_stress_results.json')


if __name__ == '__main__':
    main()
