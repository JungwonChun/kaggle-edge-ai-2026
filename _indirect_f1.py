"""Indirect F1 estimation via confidence-based proxies on val set.

Since val=100 saturates, we use:
  1. Mean confidence margin (top1 - top2 softmax)
  2. Mean entropy of softmax distribution
  3. Mean top-1 confidence
  4. Margin degradation under medium/hard perturbations
  5. ECE (Expected Calibration Error)

Then validate proxies against KNOWN hidden F1 (v20, v25, v26, v31).
Pick best-correlated proxy → predict hidden F1 for unknown models.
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
from scipy.stats import spearmanr, pearsonr

ROOT = Path('/home/jungwonchun/ml')
VAL_DIR = ROOT / 'data/competition_dataset/NEU-DET_open/validation/images'

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ALL models to evaluate. (label, onnx_path, input_size, known_hidden_F1)
MODELS = [
    # Known hidden F1 (4)
    ('v20_T12_128',       'mega_kd/best_student.onnx',                     128, 0.9392),
    ('v25_T12_128',       'ta_experiments/aug_neudet_paper.onnx',          128, 0.9723),
    ('v26_T8d_128',       'ta_experiments/t8d_neudet_paper.onnx',          128, 0.9554),
    ('v31_SA12_96',       'strong_students/sa12_96.onnx',                   96, 0.9448),
    # Unknown hidden F1
    ('v30_T12_96',        'ta_experiments/t12_96_neudet.onnx',              96, None),
    ('SA12_128',          'strong_students/sa12_128.onnx',                 128, None),
    ('MNv4_med_128',      'strong_students/mnv4_med_128.onnx',             128, None),
    ('mnv3_large_128',    'diverse/mnv3_large_128.onnx',                   128, None),
    ('effnet_b0_128',     'diverse/effnet_b0_128.onnx',                    128, None),
    ('effnetv2_s_128',    'diverse/effnetv2_s_128.onnx',                   128, None),
    ('convnextv2_atto_128','diverse/convnextv2_atto_128.onnx',             128, None),
    ('convnextv2_femto_128','diverse/convnextv2_femto_128.onnx',           128, None),
    ('convnextv2_nano_128','diverse/convnextv2_nano_128.onnx',             128, None),
    ('tinyvit_5m_128',    'diverse/tinyvit_5m_128.onnx',                   128, None),
    ('mobilevitv2_128',   'diverse/mobilevitv2_128.onnx',                  128, None),
    ('edgenext_s_128',    'diverse/edgenext_s_128.onnx',                   128, None),
    ('resnet50_128',      'diverse/resnet50_128.onnx',                     128, None),
]


def load_val_paths():
    classes = sorted([d.name for d in VAL_DIR.iterdir() if d.is_dir()])
    cls2idx = {c: i for i, c in enumerate(classes)}
    paths, labels = [], []
    for c in classes:
        for p in sorted((VAL_DIR / c).glob('*.jpg')):
            paths.append(str(p)); labels.append(cls2idx[c])
    return paths, np.array(labels), classes


def perturb(img_np, level):
    """img_np: HWC uint8 RGB. level: 'clean' | 'med' | 'hard'."""
    if level == 'clean':
        return img_np
    rng = np.random.RandomState(hash(level) & 0xffffffff)
    h, w = img_np.shape[:2]
    if level == 'med':
        ks = 19
        ang = rng.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32); k[ks//2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), ang, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks)); k /= k.sum() + 1e-8
        out = cv2.filter2D(img_np, -1, k)
        out = np.clip(out.astype(np.float32) + rng.normal(0, 10, out.shape), 0, 255).astype(np.uint8)
        delta = rng.uniform(-25, 25)
        out = np.clip(out.astype(np.float32) + delta, 0, 255).astype(np.uint8)
        return out
    if level == 'hard':
        ks = 23
        ang = rng.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32); k[ks//2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), ang, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks)); k /= k.sum() + 1e-8
        out = cv2.filter2D(img_np, -1, k)
        out = np.clip(out.astype(np.float32) + rng.normal(0, 15, out.shape), 0, 255).astype(np.uint8)
        delta = rng.uniform(-40, 40)
        out = np.clip(out.astype(np.float32) + delta, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode('.jpg', cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 30])
        out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return out


def make_batch(paths, input_size, level):
    arrs = []
    for p in paths:
        img = np.array(Image.open(p).convert('RGB'))
        img = perturb(img, level)
        img = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        arr = img.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arrs.append(arr.transpose(2, 0, 1))
    return np.stack(arrs).astype(np.float32)


def softmax(x, axis=1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x); return e / e.sum(axis=axis, keepdims=True)


def predict_probs(sess, batch, bs=32):
    in_name = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(batch), bs):
        logits = sess.run(None, {in_name: batch[i:i+bs]})[0]
        out.append(softmax(logits))
    return np.concatenate(out)


def compute_proxies(probs, labels):
    """Returns dict of proxy metrics."""
    sorted_p = np.sort(probs, axis=1)[:, ::-1]  # descending
    top1 = sorted_p[:, 0]
    top2 = sorted_p[:, 1]
    margin = top1 - top2
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    preds = probs.argmax(axis=1)
    correct_mask = preds == labels
    f1 = f1_score(labels, preds, average='macro') * 100

    # ECE: bin top-1 confidence into 10 bins, compare to accuracy in each bin
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (top1 >= bin_edges[i]) & (top1 < bin_edges[i + 1])
        if mask.sum() == 0: continue
        bin_acc = correct_mask[mask].mean()
        bin_conf = top1[mask].mean()
        ece += (mask.sum() / len(top1)) * abs(bin_acc - bin_conf)

    return {
        'f1': float(f1),
        'mean_margin': float(margin.mean()),
        'mean_entropy': float(entropy.mean()),
        'mean_top1': float(top1.mean()),
        'mean_top1_correct': float(top1[correct_mask].mean()) if correct_mask.any() else 0.0,
        'mean_top1_wrong': float(top1[~correct_mask].mean()) if (~correct_mask).any() else 1.0,
        'ece': float(ece),
        'n_correct': int(correct_mask.sum()),
        'n_total': int(len(labels)),
    }


def eval_model(onnx_path, input_size, paths, labels):
    """Returns dict with proxies for clean, med, hard."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])

    result = {}
    for level in ['clean', 'med', 'hard']:
        batch = make_batch(paths, input_size, level)
        probs = predict_probs(sess, batch)
        result[level] = compute_proxies(probs, labels)
    return result


def main():
    paths, labels, classes = load_val_paths()
    print(f'val: {len(paths)} images\n')

    all_results = []
    for label, rel, sz, hidden_f1 in MODELS:
        onnx = ROOT / rel
        if not onnx.exists():
            print(f'  [SKIP] {label} (missing {rel})')
            continue
        print(f'>>> {label}  hidden_F1={hidden_f1}')
        t0 = time.time()
        r = eval_model(onnx, sz, paths, labels)
        elapsed = time.time() - t0
        info = {'name': label, 'hidden_f1': hidden_f1, 'input_size': sz, **r}
        all_results.append(info)
        c = r['clean']; m = r['med']; h = r['hard']
        print(f'   clean:  f1={c["f1"]:6.2f}  margin={c["mean_margin"]:.3f}  '
              f'entropy={c["mean_entropy"]:.3f}  top1={c["mean_top1"]:.3f}  ece={c["ece"]:.4f}')
        print(f'   med:    f1={m["f1"]:6.2f}  margin={m["mean_margin"]:.3f}  '
              f'entropy={m["mean_entropy"]:.3f}')
        print(f'   hard:   f1={h["f1"]:6.2f}  margin={h["mean_margin"]:.3f}')
        print(f'   degrad: margin_clean−hard = {c["mean_margin"]-h["mean_margin"]:+.3f}   '
              f'eval={elapsed:.1f}s')

    # Build proxy candidate list — proxies that could correlate with hidden F1
    proxy_candidates = []
    for r in all_results:
        proxy_candidates.append({
            'name': r['name'],
            'hidden_f1': r['hidden_f1'],
            # Clean signals (model confidence on easy val)
            'p_clean_margin': r['clean']['mean_margin'],
            'p_clean_entropy_neg': -r['clean']['mean_entropy'],
            'p_clean_top1': r['clean']['mean_top1'],
            'p_clean_ece_neg': -r['clean']['ece'],
            # Stress signals (degradation)
            'p_med_f1': r['med']['f1'],
            'p_med_margin': r['med']['mean_margin'],
            'p_hard_f1': r['hard']['f1'],
            'p_hard_margin': r['hard']['mean_margin'],
            'p_margin_retention': r['hard']['mean_margin'] / (r['clean']['mean_margin'] + 1e-6),
        })

    # Correlate proxies with hidden F1 (using known models)
    known = [r for r in proxy_candidates if r['hidden_f1'] is not None]
    print(f'\n{"=" * 80}')
    print(f'Proxy validation — {len(known)} known-hidden models')
    print('-' * 80)
    if len(known) >= 3:
        proxy_names = [k for k in known[0].keys() if k.startswith('p_')]
        proxy_results = []
        for p in proxy_names:
            x = np.array([k[p] for k in known])
            y = np.array([k['hidden_f1'] for k in known])
            rho, _ = spearmanr(x, y)
            r_p, _ = pearsonr(x, y)
            proxy_results.append((p, rho, r_p))
        for p, rho, r_p in sorted(proxy_results, key=lambda x: -abs(x[1])):
            print(f'  {p:>25}  Spearman ρ={rho:+.3f}   Pearson r={r_p:+.3f}')

    # Final table — predicted hidden F1 for unknowns
    print(f'\n{"=" * 80}')
    print(f'{"model":>20} {"hidden":>8} {"clean_marg":>11} {"hard_marg":>10} '
          f'{"med_f1":>8} {"hard_f1":>8} {"retention":>10}')
    print('-' * 80)
    for p in proxy_candidates:
        h = f'{p["hidden_f1"]:.4f}' if p['hidden_f1'] is not None else '   -    '
        print(f'{p["name"]:>20} {h:>8} {p["p_clean_margin"]:>11.3f} '
              f'{p["p_hard_margin"]:>10.3f} {p["p_med_f1"]:>8.2f} '
              f'{p["p_hard_f1"]:>8.2f} {p["p_margin_retention"]:>10.3f}')

    json.dump({'results': all_results, 'proxies': proxy_candidates},
              open(ROOT / 'cv_eval/indirect_f1.json', 'w'), indent=2, default=str)
    print(f'\nSaved → cv_eval/indirect_f1.json')


if __name__ == '__main__':
    main()
