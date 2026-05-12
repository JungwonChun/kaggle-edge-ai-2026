"""Phase 2 — NEU-DET paper recipes + FastViT RandAugment.

Waits for phase 1 (TA grid) to complete, then runs:
  - aug_blur_randaug_m5 : motion blur + RandAugment m5
  - aug_blur_randaug_m9 : motion blur + RandAugment m9 (FastViT default)
  - aug_neudet_paper    : NEU-DET paper recipe (blur + rotation 15 + brightness 0.4 + flip)
  - aug_neudet_rgb      : NEU-DET + RGB channel shuffle
  - aug_neudet_trivial  : NEU-DET + TrivialAugmentWide (simpler than RandAugment)
  - aug_combined        : All of above combined (motion blur + rotation + brightness + RandAugment m5)

Uses ConvNeXt-Tiny teacher (mega_kd), KD alpha=0.3, T=4 (best from prior HP grid).
"""
import os
import json
import time
import random
import io
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import cv2
import timm
from timm.data.auto_augment import rand_augment_transform
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
EXP_DIR = ROOT / 'ta_experiments'    # same dir as phase 1, so all results compare
EXP_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
EPOCHS = 40
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
NUM_WORKERS = 4
EMA_DECAY = 0.999
STUDENT_INPUT = 128
TEACHER_INPUT = 224

KD_ALPHA = 0.3
KD_T = 4.0

STUDENT_MODEL = 'fastvit_t12.apple_in1k'

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self.shadow_buffers = {n: b.detach().clone() for n, b in model.named_buffers()}
    def update(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            for n, b in model.named_buffers():
                if n in self.shadow_buffers and b.dtype == self.shadow_buffers[n].dtype:
                    self.shadow_buffers[n].copy_(b.detach())
    def copy_to(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    p.data.copy_(self.shadow[n])
            for n, b in model.named_buffers():
                if n in self.shadow_buffers:
                    b.data.copy_(self.shadow_buffers[n])


class RandomMotionBlur:
    def __init__(self, kernel_sizes=(7, 11, 15, 19, 23), p=0.6):
        self.kernel_sizes = kernel_sizes; self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        ks = random.choice(self.kernel_sizes)
        angle = random.uniform(-180, 180)
        kernel = np.zeros((ks, ks), dtype=np.float32)
        kernel[ks // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ks, ks))
        kernel /= kernel.sum() + 1e-8
        return Image.fromarray(cv2.filter2D(np.array(img), -1, kernel))


class RGBChannelShuffle:
    """NEU-DET paper recommendation — swap RGB channels randomly."""
    def __init__(self, p=0.3):
        self.p = p
    def __call__(self, img):
        if random.random() > self.p: return img
        arr = np.array(img)
        order = [0, 1, 2]
        random.shuffle(order)
        return Image.fromarray(arr[:, :, order])


def _randaug(magnitude):
    return rand_augment_transform(
        config_str=f'rand-m{magnitude}-mstd0.5',
        hparams={'translate_const': int(0.45 * STUDENT_INPUT),
                 'img_mean': tuple(int(255 * x) for x in IMAGENET_MEAN)},
    )


# === Phase 2 augmentation recipes ===
def aug_blur_randaug_m5():
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        _randaug(5),
        transforms.RandomHorizontalFlip(),
    ])

def aug_blur_randaug_m9():
    """FastViT-default RandAugment magnitude 9."""
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        _randaug(9),
        transforms.RandomHorizontalFlip(),
    ])

def aug_neudet_paper():
    """NEU-DET paper recipe: blur + rotation ±15° + brightness Δ=0.4 + flip."""
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.2),
    ])

def aug_neudet_rgb():
    """NEU-DET + RGB channel shuffle."""
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.2),
        RGBChannelShuffle(p=0.3),
    ])

def aug_neudet_trivial():
    """NEU-DET base + TrivialAugmentWide (simpler than RandAugment)."""
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.TrivialAugmentWide(),
        transforms.RandomHorizontalFlip(),
    ])

def aug_combined():
    """All combined: blur + rotation + brightness + RandAugment m5 + RGB shuffle."""
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomRotation(15),
        _randaug(5),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.2),
        RGBChannelShuffle(p=0.3),
    ])


class DualResolutionDataset(Dataset):
    def __init__(self, root, base_pil_transform, student_size, teacher_size):
        self.dataset = datasets.ImageFolder(root)
        self.base = base_pil_transform
        self.s_sz = student_size
        self.t_sz = teacher_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
    def __len__(self): return len(self.dataset)
    def _norm(self, pil_img, sz):
        img = pil_img.resize((sz, sz), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1))
    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.base(img)
        s = self._norm(img, self.s_sz)
        t = self._norm(img, self.t_sz)
        return s, t, label


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            preds.append(model(x).argmax(dim=1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def make_eval_loader():
    eval_tf = transforms.Compose([
        transforms.Resize((STUDENT_INPUT, STUDENT_INPUT)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    return DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)


def motion_blur_pil(ks):
    def f(img):
        angle = random.uniform(-180, 180)
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ks/2, ks/2), angle, 1.0)
        k = cv2.warpAffine(k, M, (ks, ks))
        k /= k.sum() + 1e-8
        return Image.fromarray(cv2.filter2D(np.array(img), -1, k))
    return f

def gauss_noise_pil(sigma):
    def f(img):
        arr = np.array(img, dtype=np.float32)
        arr += np.random.randn(*arr.shape) * sigma
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return f

def jpeg_pil(q):
    def f(img):
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=q)
        buf.seek(0)
        return Image.open(buf).copy()
    return f

PERTURBS = {
    'clean': lambda img: img,
    'blur11': motion_blur_pil(11),
    'blur19': motion_blur_pil(19),
    'blur23': motion_blur_pil(23),
    'noise': gauss_noise_pil(8),
    'jpeg30': jpeg_pil(30),
}


def stress_eval(model):
    model.eval()
    val_ds = datasets.ImageFolder(VAL_DIR, transform=None)
    f1_per = {}
    for pname, pfn in PERTURBS.items():
        n_runs = 1 if pname in ('clean', 'jpeg30') else 3
        runs = []
        for run in range(n_runs):
            random.seed(run); np.random.seed(run)
            preds, labels = [], []
            for path, label in val_ds.samples:
                img = Image.open(path).convert('RGB')
                img = pfn(img)
                img = img.resize((STUDENT_INPUT, STUDENT_INPUT), Image.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 255.0
                arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
                t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
                with torch.no_grad():
                    pred = model(t).argmax(dim=1).cpu().item()
                preds.append(pred); labels.append(label)
            f1 = f1_score(labels, preds, average='macro') * 100
            runs.append(f1)
        f1_per[pname] = float(np.mean(runs))
    stress_keys = [k for k in f1_per if k != 'clean']
    f1_per['stress_avg'] = float(np.mean([f1_per[k] for k in stress_keys]))
    return f1_per


def run_experiment(name, aug_fn, teacher, train_loader_factory, val_loader):
    meta_path = EXP_DIR / f'{name}.json'
    ckpt_path = EXP_DIR / f'{name}.pth'
    if meta_path.exists():
        print(f'  [SKIP] {name}')
        return json.load(open(meta_path))

    seed_everything(SEED)
    train_loader = train_loader_factory(aug_fn)

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

    best_f1 = 0
    best_state = None
    best_used_ema = False
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        student.train()
        for x_s, x_t, y in train_loader:
            x_s = x_s.to(DEVICE, non_blocking=True)
            x_t = x_t.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x_t)
            s_logits = student(x_s)
            hard = F.cross_entropy(s_logits, y, label_smoothing=LABEL_SMOOTHING)
            log_p_s = F.log_softmax(s_logits / KD_T, dim=-1)
            p_t = F.softmax(t_logits / KD_T, dim=-1)
            soft = F.kl_div(log_p_s, p_t, reduction='batchmean') * (KD_T * KD_T)
            loss = KD_ALPHA * hard + (1 - KD_ALPHA) * soft
            optimizer.zero_grad()
            loss.backward(); optimizer.step()
            ema.update(student)
        scheduler.step()
        raw_f1 = evaluate(student, val_loader)
        ema_model = deepcopy(student); ema.copy_to(ema_model)
        ema_f1 = evaluate(ema_model, val_loader)
        cand = max(raw_f1, ema_f1)
        if cand > best_f1:
            best_f1 = cand
            best_used_ema = ema_f1 >= raw_f1
            best_state = ema_model.state_dict() if best_used_ema else student.state_dict()
    train_time = time.time() - t0

    # Stress eval
    eval_model = timm.create_model(STUDENT_MODEL, pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    eval_model.load_state_dict(best_state)
    f1_per = stress_eval(eval_model)

    torch.save({'state_dict': best_state, 'model_name': STUDENT_MODEL,
                'input_size': STUDENT_INPUT, 'val_macro_f1': best_f1,
                'strategy': 'full', 'aug': name, 'used_ema': best_used_ema}, ckpt_path)

    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    info = {'name': name, 'strategy': 'full', 'aug': name,
            'val_macro_f1': best_f1, 'used_ema': best_used_ema,
            'perturb_f1': f1_per,
            'train_time_sec': train_time,
            'trainable_M': float(n_train / 1e6)}
    json.dump(info, open(meta_path, 'w'), indent=2, default=str)
    print(f'  val_f1={best_f1:.2f}  stress_avg={f1_per["stress_avg"]:.2f}  time={train_time:.0f}s')
    return info


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def export_onnx(state_dict, onnx_path):
    model = timm.create_model(STUDENT_MODEL, pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict)
    model.eval()
    n = reparameterize(model)
    dummy = torch.zeros(1, 3, STUDENT_INPUT, STUDENT_INPUT)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    return n


def wait_for_phase1():
    """Block until phase 1 (TA grid) finishes."""
    print('Waiting for phase 1 grid to finish...')
    target = 12   # number of phase-1 experiments
    while True:
        # Phase 1 experiments are aug_zero, aug_hflip, ..., lora_flip2
        phase1_names = ['aug_zero', 'aug_hflip', 'aug_flip2', 'aug_flip_color',
                        'aug_current_no_erase', 'aug_blur_only',
                        'linear_probe', 'partial_finetune', 'lora_r8',
                        'lp_aug_flip2', 'partial_flip2', 'lora_flip2']
        done = sum(1 for n in phase1_names if (EXP_DIR / f'{n}.json').exists())
        if done >= target:
            print(f'  Phase 1 done ({done}/{target})')
            return
        print(f'  Phase 1 progress: {done}/{target} (waiting 30s)')
        time.sleep(30)


def main():
    print('=' * 70)
    print('Phase 2 — NEU-DET paper + FastViT recipes')
    print('=' * 70)

    wait_for_phase1()

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'\nTeacher val_f1: {tckpt["val_macro_f1"]:.2f}')

    val_loader = make_eval_loader()

    def train_loader_factory(aug_fn):
        base_tf = aug_fn()
        train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, STUDENT_INPUT, TEACHER_INPUT)
        return DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)

    EXPERIMENTS = [
        ('aug_blur_randaug_m5',   aug_blur_randaug_m5),
        ('aug_blur_randaug_m9',   aug_blur_randaug_m9),
        ('aug_neudet_paper',      aug_neudet_paper),
        ('aug_neudet_rgb',        aug_neudet_rgb),
        ('aug_neudet_trivial',    aug_neudet_trivial),
        ('aug_combined',          aug_combined),
    ]

    results = []
    t_start = time.time()
    for i, (name, aug_fn) in enumerate(EXPERIMENTS, 1):
        print(f'\n[P2 {i}/{len(EXPERIMENTS)}] {name}')
        info = run_experiment(name, aug_fn, teacher, train_loader_factory, val_loader)
        results.append(info)

    # Compile ALL results (phase 1 + 2) and rank
    all_results = []
    for f in EXP_DIR.glob('*.json'):
        if f.name in ('ta_results.json',): continue
        try:
            all_results.append(json.load(open(f)))
        except Exception:
            pass

    all_results.sort(key=lambda r: -r['perturb_f1']['stress_avg'])
    json.dump(all_results, open(EXP_DIR / 'ta_results_all.json', 'w'), indent=2, default=str)

    print('\n' + '=' * 95)
    print('FINAL RANKING — all experiments (phase 1 + phase 2)')
    print('=' * 95)
    print(f'{"rank":>4} {"name":>26} {"strat":>8} {"trainM":>7} {"val":>7} {"stress":>7} {"blur23":>7}')
    print('-' * 95)
    for i, r in enumerate(all_results, 1):
        print(f'{i:4d} {r["name"]:>26} {r.get("strategy", "?"):>8} {r.get("trainable_M", -1):>7.2f} '
              f'{r["val_macro_f1"]:>7.2f} {r["perturb_f1"]["stress_avg"]:>7.2f} '
              f'{r["perturb_f1"]["blur23"]:>7.2f}')

    # Export best
    best = all_results[0]
    print(f'\nBEST: {best["name"]} (stress {best["perturb_f1"]["stress_avg"]:.2f})')
    best_ckpt = EXP_DIR / f'{best["name"]}.pth'
    best_onnx = EXP_DIR / 'best_overall.onnx'
    bs = torch.load(best_ckpt, map_location='cpu')
    try:
        n = export_onnx(bs['state_dict'], best_onnx)
        print(f'Exported best → {best_onnx} (reparam {n})')
    except Exception as e:
        print(f'ONNX export failed: {e}')

    print(f'\nPHASE 2 TIME: {(time.time()-t_start)/60:.1f} min')


if __name__ == '__main__':
    main()
