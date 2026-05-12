"""TA-guided experiments — Augmentation ablation + Linear Probe + LoRA + Partial Finetune.

Based on TA tip:
  1. Augmentation must match test distribution
  2. Linear Probe → LoRA → Partial → Full → Scratch (try simpler first)
  3. Feature analysis helps diagnose

Each experiment uses KD with our ConvNeXt-Tiny teacher.
Seed=42. Mixed-input KD. Stress-eval for selection.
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
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
EXP_DIR = ROOT / 'ta_experiments'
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

# Best KD config from HP grid so far
KD_ALPHA = 0.3
KD_T = 4.0

STUDENT_MODEL = 'fastvit_t12.apple_in1k'

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


# -------- EMA --------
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


# -------- Augmentation variants --------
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


def aug_zero():
    return transforms.Compose([])

def aug_hflip():
    return transforms.Compose([transforms.RandomHorizontalFlip()])

def aug_flip2():
    return transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()])

def aug_flip_color():
    return transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
    ])

def aug_current():
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    ])

def aug_blur_only():
    """Just blur, no other augmentation."""
    return transforms.Compose([
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
    ])


# -------- Dual-resolution dataset --------
class DualResolutionDataset(Dataset):
    def __init__(self, root, base_pil_transform, student_size, teacher_size, add_erasing=False):
        self.dataset = datasets.ImageFolder(root)
        self.base = base_pil_transform
        self.s_sz = student_size
        self.t_sz = teacher_size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)
        self.erase = transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)) if add_erasing else None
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
        if self.erase is not None:
            s = self.erase(s)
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


# -------- Capacity strategies --------
def freeze_backbone(model):
    """Freeze all params except classifier head (last layer)."""
    for name, p in model.named_parameters():
        if 'head' in name or 'fc' in name or 'classifier' in name:
            p.requires_grad = True
        else:
            p.requires_grad = False


def freeze_except_last_stage(model):
    """Freeze all except final block + head — partial fine-tune."""
    # For FastViT in timm: typical structure has stages 0-3 + head
    # Freeze stem + stages 0-2, leave stage 3 + head trainable
    for name, p in model.named_parameters():
        p.requires_grad = False
    # Re-enable last stage and head
    trainable_prefixes = ['stages.3', 'stages.4', 'final_conv', 'head', 'classifier', 'fc']
    for name, p in model.named_parameters():
        if any(name.startswith(pref) or pref in name for pref in trainable_prefixes):
            p.requires_grad = True


def apply_lora(model, rank=8, alpha=16):
    """Apply LoRA to linear layers in attention/MLP. Simple impl."""
    from torch.nn import Linear
    lora_mods = []
    for name, mod in list(model.named_modules()):
        # Target linear layers within attention/MLP-ish blocks
        if isinstance(mod, Linear) and ('mlp' in name.lower() or 'attn' in name.lower() or 'proj' in name.lower()):
            parent_name = '.'.join(name.split('.')[:-1])
            attr = name.split('.')[-1]
            parent = model
            for p_name in parent_name.split('.'):
                if p_name:
                    parent = getattr(parent, p_name)
            in_f, out_f = mod.in_features, mod.out_features
            # Freeze original linear
            mod.weight.requires_grad = False
            if mod.bias is not None:
                mod.bias.requires_grad = False
            # Add LoRA bypass
            class LoRALinear(nn.Module):
                def __init__(self, base, rank, alpha):
                    super().__init__()
                    self.base = base
                    self.lora_a = nn.Linear(base.in_features, rank, bias=False)
                    self.lora_b = nn.Linear(rank, base.out_features, bias=False)
                    nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
                    nn.init.zeros_(self.lora_b.weight)
                    self.scale = alpha / rank
                def forward(self, x):
                    return self.base(x) + self.scale * self.lora_b(self.lora_a(x))
            new_mod = LoRALinear(mod, rank, alpha)
            setattr(parent, attr, new_mod)
            lora_mods.append(name)
    # Always train head
    for name, p in model.named_parameters():
        if 'head' in name or 'fc' in name or 'classifier' in name:
            p.requires_grad = True
    return len(lora_mods)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_kd(model, train_loader, val_loader, teacher, lr=LR, epochs=EPOCHS):
    optimizer = optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    ema = EMA(model)
    best_f1 = 0
    best_state = None
    best_used_ema = False
    for epoch in range(1, epochs + 1):
        model.train()
        for x_s, x_t, y in train_loader:
            x_s = x_s.to(DEVICE, non_blocking=True)
            x_t = x_t.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x_t)
            s_logits = model(x_s)
            hard = F.cross_entropy(s_logits, y, label_smoothing=LABEL_SMOOTHING)
            log_p_s = F.log_softmax(s_logits / KD_T, dim=-1)
            p_t = F.softmax(t_logits / KD_T, dim=-1)
            soft = F.kl_div(log_p_s, p_t, reduction='batchmean') * (KD_T * KD_T)
            loss = KD_ALPHA * hard + (1 - KD_ALPHA) * soft
            optimizer.zero_grad()
            loss.backward(); optimizer.step()
            ema.update(model)
        scheduler.step()
        raw_f1 = evaluate(model, val_loader)
        ema_model = deepcopy(model); ema.copy_to(ema_model)
        ema_f1 = evaluate(ema_model, val_loader)
        cand = max(raw_f1, ema_f1)
        if cand > best_f1:
            best_f1 = cand
            best_used_ema = ema_f1 >= raw_f1
            best_state = ema_model.state_dict() if best_used_ema else model.state_dict()
    return best_f1, best_state, best_used_ema


# -------- Stress eval --------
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


def run_experiment(name, aug_fn, strategy='full', erasing=False):
    """strategy: 'full' | 'linear' | 'lora' | 'partial'"""
    meta_path = EXP_DIR / f'{name}.json'
    if meta_path.exists():
        print(f'  [SKIP] {name}')
        return json.load(open(meta_path))

    seed_everything(SEED)
    base_tf = aug_fn()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, STUDENT_INPUT, TEACHER_INPUT,
                                     add_erasing=erasing)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader()

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)

    # Apply capacity strategy
    if strategy == 'linear':
        freeze_backbone(student)
    elif strategy == 'partial':
        freeze_except_last_stage(student)
    elif strategy == 'lora':
        apply_lora(student, rank=8, alpha=16)
        student = student.to(DEVICE)

    n_train = count_trainable(student)
    n_total = sum(p.numel() for p in student.parameters())
    print(f'  trainable: {n_train/1e6:.2f}M / {n_total/1e6:.2f}M ({100*n_train/n_total:.1f}%)')

    # Higher LR for linear probe (only head)
    lr = 5e-3 if strategy == 'linear' else LR
    t0 = time.time()
    best_f1, best_state, best_used_ema = train_kd(student, train_loader, val_loader, teacher,
                                                   lr=lr, epochs=EPOCHS)
    train_time = time.time() - t0

    # Stress eval — load best state into a fresh model (avoids LoRA serialization quirks)
    if strategy == 'lora':
        # Re-create with same structure for eval
        eval_model = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
        apply_lora(eval_model, rank=8, alpha=16)
        eval_model = eval_model.to(DEVICE)
        eval_model.load_state_dict(best_state)
    else:
        eval_model = timm.create_model(STUDENT_MODEL, pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
        eval_model.load_state_dict(best_state)

    f1_per = stress_eval(eval_model)

    # Save
    ckpt_path = EXP_DIR / f'{name}.pth'
    torch.save({'state_dict': best_state, 'model_name': STUDENT_MODEL,
                'input_size': STUDENT_INPUT, 'val_macro_f1': best_f1,
                'strategy': strategy, 'aug': name,
                'used_ema': best_used_ema}, ckpt_path)

    info = {'name': name, 'strategy': strategy, 'aug': name,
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


def export_onnx(state_dict, onnx_path, has_lora=False):
    if has_lora:
        # LoRA model: re-create structure
        model = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES)
        apply_lora(model, rank=8, alpha=16)
        model.load_state_dict(state_dict)
    else:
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


def main():
    global teacher
    print('=' * 70)
    print('TA-guided experiments')
    print('=' * 70)
    # Load teacher
    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    # Experiment list
    EXPERIMENTS = [
        # Aug ablation (full finetune)
        ('aug_zero',         aug_zero,        'full', False),
        ('aug_hflip',        aug_hflip,       'full', False),
        ('aug_flip2',        aug_flip2,       'full', False),
        ('aug_flip_color',   aug_flip_color,  'full', False),
        ('aug_current_no_erase', aug_current, 'full', False),
        ('aug_blur_only',    aug_blur_only,   'full', False),

        # Capacity strategies (with current aug, no erasing)
        ('linear_probe',     aug_current,     'linear',  False),
        ('partial_finetune', aug_current,     'partial', False),
        ('lora_r8',          aug_current,     'lora',    False),

        # Capacity × minimal aug
        ('lp_aug_flip2',     aug_flip2,       'linear',  False),
        ('partial_flip2',    aug_flip2,       'partial', False),
        ('lora_flip2',       aug_flip2,       'lora',    False),
    ]

    results = []
    t_start = time.time()
    for i, (name, aug_fn, strategy, erasing) in enumerate(EXPERIMENTS, 1):
        print(f'\n[{i}/{len(EXPERIMENTS)}] {name}  (strategy={strategy})')
        info = run_experiment(name, aug_fn, strategy, erasing)
        results.append(info)

    # Compile + rank
    results.sort(key=lambda r: -r['perturb_f1']['stress_avg'])
    json.dump(results, open(EXP_DIR / 'ta_results.json', 'w'), indent=2, default=str)

    print('\n' + '=' * 90)
    print('FINAL RANKING (by stress_avg)')
    print('=' * 90)
    print(f'{"rank":>4} {"name":>26} {"strat":>8} {"trainM":>7} {"val":>7} {"stress":>7} {"blur23":>7}')
    print('-' * 90)
    for i, r in enumerate(results, 1):
        print(f'{i:4d} {r["name"]:>26} {r["strategy"]:>8} {r["trainable_M"]:>7.2f} '
              f'{r["val_macro_f1"]:>7.2f} {r["perturb_f1"]["stress_avg"]:>7.2f} '
              f'{r["perturb_f1"]["blur23"]:>7.2f}')

    # Export best
    best = results[0]
    print(f'\nBEST: {best["name"]} (stress {best["perturb_f1"]["stress_avg"]:.2f})')
    best_ckpt = EXP_DIR / f'{best["name"]}.pth'
    best_onnx = EXP_DIR / 'best_ta.onnx'
    bs = torch.load(best_ckpt, map_location='cpu')
    has_lora = best['strategy'] == 'lora'
    try:
        n = export_onnx(bs['state_dict'], best_onnx, has_lora=has_lora)
        print(f'Exported best → {best_onnx} (reparam {n})')
    except Exception as e:
        print(f'ONNX export failed: {e}')

    print(f'\nTOTAL: {(time.time()-t_start)/60:.1f} min')


if __name__ == '__main__':
    main()
