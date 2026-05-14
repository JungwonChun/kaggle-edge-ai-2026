"""v25 recipe + RandomResizedCrop + CLAHE + mild MixUp.

Same: FastViT-T12 @ 128 + ConvNeXt-T KD + aug_neudet base
Added:
  - RandomResizedCrop(scale=(0.8, 1.0))   # 표준 ImageNet recipe 누락된 부분
  - CLAHE preprocessing                    # 산업 결함 검사 표준
  - Mild MixUp α=0.05                      # 강한 건 실패, mild 미시도
"""
import os, json, time, random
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
OUT_DIR = ROOT / 'data_plus'
OUT_DIR.mkdir(exist_ok=True)
TEACHER_CKPT = ROOT / 'mega_kd/teacher_convnext.pth'

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
SEED = 42
EPOCHS = 50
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

MIXUP_ALPHA = 0.05      # mild
USE_CLAHE = True
USE_RANDOMRESIZED = True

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


class RandomCLAHE:
    """CLAHE on L channel of LAB, prob p."""
    def __init__(self, p=0.5, clip_limit=2.0, tile=(8, 8)):
        self.p = p
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    def __call__(self, img):
        if random.random() > self.p: return img
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(out)


def aug_data_plus():
    tfs = []
    if USE_RANDOMRESIZED:
        # Crop a slightly smaller region, then it will be resized in dataset
        tfs.append(transforms.RandomResizedCrop(STUDENT_INPUT, scale=(0.8, 1.0), ratio=(0.9, 1.1)))
    tfs += [
        RandomMotionBlur(p=0.6),
    ]
    if USE_CLAHE:
        tfs.append(RandomCLAHE(p=0.5))
    tfs += [
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.2),
    ]
    return transforms.Compose(tfs)


class DualResolutionDataset(Dataset):
    """When RandomResizedCrop is in base transforms, output is already STUDENT_INPUT.
    For teacher we re-resize to TEACHER_INPUT.
    """
    def __init__(self, root, base, student_size, teacher_size):
        self.dataset = datasets.ImageFolder(root)
        self.base = base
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
        img = self.base(img)   # If RandomResizedCrop, img is already STUDENT_INPUT sized
        return self._norm(img, self.s_sz), self._norm(img, self.t_sz), label


def mixup_batch(x_s, x_t, y, alpha):
    """Mild MixUp on student+teacher inputs and labels."""
    if alpha <= 0: return x_s, x_t, y, None, 1.0
    lam = np.random.beta(alpha, alpha)
    perm = torch.randperm(x_s.size(0)).to(x_s.device)
    return (lam * x_s + (1 - lam) * x_s[perm],
            lam * x_t + (1 - lam) * x_t[perm],
            y, y[perm], lam)


def make_eval_loader(size):
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return DataLoader(datasets.ImageFolder(VAL_DIR, transform=eval_tf),
                      batch_size=32, shuffle=False, num_workers=2, pin_memory=True)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
        preds.append(model(x).argmax(1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def main():
    print('v25 Data+ recipe: aug_neudet + RandomResizedCrop + CLAHE + mild MixUp')
    print(f'Epochs {EPOCHS}, LR {LR}, MixUp α {MIXUP_ALPHA}')
    seed_everything(SEED)

    tckpt = torch.load(TEACHER_CKPT, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Teacher val_f1: {tckpt["val_macro_f1"]:.2f}\n')

    base_tf = aug_data_plus()
    train_ds = DualResolutionDataset(TRAIN_DIR, base_tf, STUDENT_INPUT, TEACHER_INPUT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = make_eval_loader(STUDENT_INPUT)
    classes = train_ds.dataset.classes

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    print(f'Student params: {n_params/1e6:.2f}M')

    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
    ema = EMA(student)

    best_f1 = -1
    best_state = None
    best_used_ema = False
    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        student.train()
        for x_s, x_t, y in train_loader:
            x_s = x_s.to(DEVICE, non_blocking=True)
            x_t = x_t.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            x_s, x_t, y_a, y_b, lam = mixup_batch(x_s, x_t, y, MIXUP_ALPHA)
            with torch.no_grad():
                t_logits = teacher(x_t)
            s_logits = student(x_s)
            if y_b is not None:
                hard = lam * F.cross_entropy(s_logits, y_a, label_smoothing=LABEL_SMOOTHING) + \
                       (1 - lam) * F.cross_entropy(s_logits, y_b, label_smoothing=LABEL_SMOOTHING)
            else:
                hard = F.cross_entropy(s_logits, y_a, label_smoothing=LABEL_SMOOTHING)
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
        if epoch <= 5 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f'  [Ep {epoch:02d}] raw={raw_f1:.2f}  EMA={ema_f1:.2f}')
        if cand > best_f1:
            best_f1 = cand
            best_used_ema = ema_f1 >= raw_f1
            best_state = ema_model.state_dict() if best_used_ema else student.state_dict()
            best_state = {k: v.detach().clone() for k, v in best_state.items()}

    train_time = time.time() - t_start
    print(f'\nBest val_f1: {best_f1:.2f} (used_ema={best_used_ema}) train={train_time:.0f}s')

    # Save + export
    ckpt = OUT_DIR / 'v25_data_plus.pth'
    torch.save({'state_dict': best_state, 'model_name': STUDENT_MODEL,
                'class_names': classes, 'input_size': STUDENT_INPUT,
                'val_macro_f1': best_f1, 'used_ema': best_used_ema}, ckpt)

    m = timm.create_model(STUDENT_MODEL, pretrained=False, num_classes=NUM_CLASSES)
    m.load_state_dict(best_state); m.eval()
    n_rep = reparameterize(m)
    onnx_path = OUT_DIR / 'v25_data_plus.onnx'
    dummy = torch.zeros(1, 3, STUDENT_INPUT, STUDENT_INPUT)
    with torch.inference_mode():
        torch.onnx.export(m, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(f'Exported {onnx_path} (reparam {n_rep} submodules)')

    # Local benchmark
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    inputs = [np.zeros((min(32, 180-i*32), 3, STUDENT_INPUT, STUDENT_INPUT), dtype=np.float32) for i in range(6)]
    _ = sess.run(None, {'input': inputs[0]}); _ = sess.run(None, {'input': inputs[0]})
    times = []
    for _ in range(3):
        t = time.perf_counter()
        for b in inputs:
            _ = sess.run(None, {'input': b})
        times.append(time.perf_counter() - t)
    local_t = min(times)
    print(f'Local: {local_t:.3f}s  Kaggle est: {local_t*6.65:.2f}s')

    info = {'val_f1': float(best_f1), 'used_ema': bool(best_used_ema),
            'train_sec': float(train_time), 'local_180_sec': float(local_t),
            'kaggle_est_sec': float(local_t * 6.65),
            'features': ['aug_neudet', 'RandomResizedCrop', 'CLAHE', 'MixUp_0.05']}
    json.dump(info, open(OUT_DIR / 'v25_data_plus.json', 'w'), indent=2, default=str)
    print(f'Saved.')


if __name__ == '__main__':
    main()
