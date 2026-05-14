"""Feature representation analysis for trained models.

For each .pth checkpoint:
  1. Extract penultimate features on val (180 images)
  2. Compute:
     - Silhouette score (per-class cluster cohesion)
     - kNN accuracy (k=5, leave-one-out CV on val features)
     - Inter-class / intra-class distance ratio
     - Linear-Probe F1 (train LR on train features, eval on val)
  3. t-SNE plot for top candidates

Goal: differentiate models even when val_f1=100, using feature space quality.
"""
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
import timm
from sklearn.metrics import f1_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path('/home/jungwonchun/ml')
OUT_DIR = ROOT / 'feature_analysis'
OUT_DIR.mkdir(exist_ok=True)

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Known hidden F1 for validating proxies
HIDDEN_F1 = {
    'mega_kd/student_seed42': 0.9392,           # v20
    'ta_experiments/aug_neudet_paper': 0.9723,  # v25
    'ta_experiments/t8d_neudet_paper': 0.9554,  # v26
    'strong_students/sa12_96': 0.9448,          # v31
}

# Models to evaluate
MODELS = [
    # Known hidden F1
    ('v20_T12_128_seed42',  'mega_kd/student_seed42.pth',              'fastvit_t12.apple_in1k', 128, 0.9392),
    ('v25_T12_128',         'ta_experiments/aug_neudet_paper.pth',     'fastvit_t12.apple_in1k', 128, 0.9723),
    ('v26_T8d_128',         'ta_experiments/t8d_neudet_paper.pth',     'fastvit_t12.apple_in1k', 128, 0.9554),  # actually T12
    ('v31_SA12_96',         'strong_students/sa12_96.pth',             'fastvit_sa12.apple_dist_in1k', 96, 0.9448),
    # Unknown hidden F1 — new
    ('mnv3_large_128',      'diverse/mnv3_large_128.pth',              'mobilenetv3_large_100.ra_in1k', 128, None),
    ('effnet_b0_128',       'diverse/effnet_b0_128.pth',               'efficientnet_b0.ra_in1k', 128, None),
    ('effnetv2_s_128',      'diverse/effnetv2_s_128.pth',              'tf_efficientnetv2_s.in21k_ft_in1k', 128, None),
    ('convnextv2_atto_128', 'diverse/convnextv2_atto_128.pth',         'convnextv2_atto.fcmae_ft_in1k', 128, None),
    ('convnextv2_femto_128','diverse/convnextv2_femto_128.pth',        'convnextv2_femto.fcmae_ft_in1k', 128, None),
    ('convnextv2_nano_128', 'diverse/convnextv2_nano_128.pth',         'convnextv2_nano.fcmae_ft_in22k_in1k', 128, None),
    ('tinyvit_5m_128',      'diverse/tinyvit_5m_128.pth',              'tiny_vit_5m_224.in1k', 128, None),
    ('mobilevitv2_128',     'diverse/mobilevitv2_128.pth',             'mobilevitv2_100.cvnets_in1k', 128, None),
    ('edgenext_s_128',      'diverse/edgenext_s_128.pth',              'edgenext_small.usi_in1k', 128, None),
    ('resnet50_128',        'diverse/resnet50_128.pth',                'resnet50.a1_in1k', 128, None),
    ('SA12_128',            'strong_students/sa12_128.pth',            'fastvit_sa12.apple_dist_in1k', 128, None),
    ('MNv4_med_128',        'strong_students/mnv4_med_128.pth',        'mobilenetv4_conv_medium.e500_r256_in1k', 128, None),
    ('v30_T12_96',          'ta_experiments/t12_96_neudet.pth',        'fastvit_t12.apple_in1k', 96, None),
]


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_loader(root, size, batch=64):
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return DataLoader(datasets.ImageFolder(root, transform=tf),
                      batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)


@torch.no_grad()
def extract_features(model, loader):
    """Use timm forward_features then global pool."""
    model.eval()
    feats, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        f = model.forward_features(x)
        # Global pool — try multiple strategies
        if f.dim() == 4:
            f = f.mean(dim=(2, 3))  # spatial mean
        elif f.dim() == 3:
            f = f.mean(dim=1)        # token mean
        feats.append(f.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def compute_metrics(feat_val, lab_val, feat_train=None, lab_train=None):
    """Returns dict of feature-quality metrics."""
    metrics = {}

    # Silhouette score on val
    try:
        metrics['silhouette_val'] = float(silhouette_score(feat_val, lab_val))
    except Exception:
        metrics['silhouette_val'] = None

    # Inter/intra-class distance ratio on val
    classes = np.unique(lab_val)
    centroids = np.stack([feat_val[lab_val == c].mean(0) for c in classes])
    intra = np.mean([np.mean(np.linalg.norm(feat_val[lab_val == c] - centroids[i], axis=1))
                     for i, c in enumerate(classes)])
    inter = 0
    n = 0
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            inter += np.linalg.norm(centroids[i] - centroids[j])
            n += 1
    inter = inter / n
    metrics['inter_intra_ratio'] = float(inter / (intra + 1e-9))

    # kNN F1 on val with leave-one-out (cross-validated)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    knn_f1s = []
    for tr, te in skf.split(feat_val, lab_val):
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(feat_val[tr], lab_val[tr])
        pred = knn.predict(feat_val[te])
        knn_f1s.append(f1_score(lab_val[te], pred, average='macro'))
    metrics['knn_f1_val_5fold'] = float(np.mean(knn_f1s) * 100)
    metrics['knn_f1_std'] = float(np.std(knn_f1s) * 100)

    # Linear Probe: train on train features, eval on val features
    if feat_train is not None and lab_train is not None:
        try:
            lp = LogisticRegression(max_iter=1000, C=1.0)
            lp.fit(feat_train, lab_train)
            pred = lp.predict(feat_val)
            metrics['lp_train2val_f1'] = float(f1_score(lab_val, pred, average='macro') * 100)
        except Exception as e:
            metrics['lp_train2val_f1'] = None
            print(f'  LP failed: {e}')

    return metrics


def eval_model(label, pth_rel, timm_id, input_size):
    pth = ROOT / pth_rel
    if not pth.exists():
        return None
    ckpt = torch.load(pth, map_location=DEVICE)
    state = ckpt.get('state_dict', ckpt)
    model = timm.create_model(timm_id, pretrained=False, num_classes=6).to(DEVICE)
    try:
        model.load_state_dict(state)
    except Exception as e:
        # Some keys might differ (e.g., reparam states)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(missing) > 50:
            return {'error': f'load_state_dict failed: missing={len(missing)}'}
    model.eval()

    val_loader = make_loader(VAL_DIR, input_size)
    train_loader = make_loader(TRAIN_DIR, input_size, batch=64)

    feat_val, lab_val = extract_features(model, val_loader)
    feat_train, lab_train = extract_features(model, train_loader)

    metrics = compute_metrics(feat_val, lab_val, feat_train, lab_train)
    metrics['feat_dim'] = int(feat_val.shape[1])
    metrics['n_val'] = int(len(feat_val))
    metrics['n_train'] = int(len(feat_train))
    return metrics, feat_val, lab_val


def main():
    all_results = []
    for label, pth_rel, timm_id, sz, hidden in MODELS:
        if not (ROOT / pth_rel).exists():
            print(f'  [SKIP] {label} (missing)')
            continue
        print(f'>>> {label}  hidden_F1={hidden}')
        t0 = time.time()
        try:
            res = eval_model(label, pth_rel, timm_id, sz)
            if res is None:
                continue
            if isinstance(res, dict) and 'error' in res:
                print(f'   ERROR: {res["error"]}')
                continue
            metrics, feat_val, lab_val = res
            elapsed = time.time() - t0
            def _fmt(x, spec='.4f'):
                if x is None: return '  -  '
                return f'{x:{spec}}'
            print(f'   feat_dim={metrics["feat_dim"]}  '
                  f'silhouette={_fmt(metrics["silhouette_val"])}  '
                  f'inter/intra={_fmt(metrics["inter_intra_ratio"], ".3f")}')
            print(f'   knn_5fold={_fmt(metrics["knn_f1_val_5fold"], ".2f")}±'
                  f'{_fmt(metrics["knn_f1_std"], ".2f")}  '
                  f'LP(train→val)={_fmt(metrics.get("lp_train2val_f1"), ".2f")}  '
                  f'eval={elapsed:.1f}s')
            all_results.append({'name': label, 'hidden_f1': hidden, **metrics})
        except Exception as e:
            print(f'   ERROR: {type(e).__name__}: {e}')
            import traceback; traceback.print_exc()
            continue

    # Correlate proxies with known hidden F1
    from scipy.stats import spearmanr
    known = [r for r in all_results if r['hidden_f1'] is not None]
    print(f'\n{"=" * 80}')
    print(f'Proxy validation — {len(known)} known-hidden models')
    print('-' * 80)
    if len(known) >= 3:
        proxies = ['silhouette_val', 'inter_intra_ratio', 'knn_f1_val_5fold', 'lp_train2val_f1']
        for p in proxies:
            x = np.array([k[p] for k in known if k.get(p) is not None])
            y = np.array([k['hidden_f1'] for k in known if k.get(p) is not None])
            if len(x) >= 3:
                rho, _ = spearmanr(x, y)
                print(f'  {p:>22}  Spearman ρ = {rho:+.3f}')

    # Print final table
    print(f'\n{"=" * 110}')
    print(f'{"model":>22} {"hidden":>8} {"feat_dim":>8} {"silh":>7} '
          f'{"inter/intra":>11} {"knn_5fold":>11} {"LP":>7}')
    print('-' * 110)
    for r in all_results:
        h = f'{r["hidden_f1"]:.4f}' if r['hidden_f1'] is not None else '   -    '
        sil = f'{r["silhouette_val"]:.4f}' if r["silhouette_val"] is not None else '  -  '
        knn = f'{r["knn_f1_val_5fold"]:.2f}±{r["knn_f1_std"]:.1f}' if r.get('knn_f1_val_5fold') is not None else '  -  '
        lp = f'{r["lp_train2val_f1"]:.2f}' if r.get('lp_train2val_f1') is not None else '  -  '
        print(f'{r["name"]:>22} {h:>8} {r["feat_dim"]:>8} {sil:>7} '
              f'{r["inter_intra_ratio"]:>11.3f} {knn:>11} {lp:>7}')

    json.dump(all_results, open(OUT_DIR / 'feature_analysis.json', 'w'), indent=2, default=str)
    print(f'\nSaved → {OUT_DIR / "feature_analysis.json"}')


if __name__ == '__main__':
    main()
