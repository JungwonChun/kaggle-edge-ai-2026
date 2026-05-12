"""Knowledge Distillation pipeline.

Stage 1: Train teacher (ResNet50, ImageNet pretrained, input 128).
Stage 2: Train student (FastViT-T12, input 128) with KD loss:
            L = α × CE(student, label, label_smoothing)
              + (1-α) × T² × KL(softmax(student/T), softmax(teacher/T))

Both teacher and student see the same 128×128 input (same augmentation).
Saves student.pth + student.onnx for downstream use.
"""
import os
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
import cv2
import timm
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
KD_DIR = ROOT / 'kd_models'
KD_DIR.mkdir(exist_ok=True)

DATA_ROOT = ROOT / 'data/competition_dataset/NEU-DET_open'
TRAIN_DIR = str(DATA_ROOT / 'train/images')
VAL_DIR = str(DATA_ROOT / 'validation/images')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 6
EPOCHS_TEACHER = 30
EPOCHS_STUDENT = 40   # KD often benefits from longer training
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
INPUT_SIZE = 128
SEED = 42

# KD hyperparameters
KD_ALPHA = 0.3   # weight on hard label CE (teacher signal gets 0.7)
KD_T = 4.0       # temperature

TEACHER_MODEL = 'convnext_tiny.in12k_ft_in1k'  # 84.0% top-1, stronger than ResNet50
STUDENT_MODEL = 'fastvit_t12.apple_in1k'

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True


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


def make_loaders():
    train_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        RandomMotionBlur(p=0.6),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
    return (DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                       num_workers=4, pin_memory=True),
            DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=4, pin_memory=True),
            train_ds.classes)


def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            preds.append(model(x).argmax(dim=1).cpu().numpy()); labels.append(y.cpu().numpy())
    return f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100


# ---------------- Stage 1: Teacher ----------------
def train_teacher():
    teacher_ckpt = KD_DIR / 'teacher_convnext_tiny.pth'
    if teacher_ckpt.exists():
        print(f'[TEACHER] {teacher_ckpt.name} exists, skipping')
        return teacher_ckpt
    print(f'[TEACHER] Training {TEACHER_MODEL} for {EPOCHS_TEACHER} epochs')
    seed_everything(SEED)
    train_loader, val_loader, classes = make_loaders()
    model = timm.create_model(TEACHER_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_TEACHER, eta_min=LR * 0.01)
    best_f1 = 0
    for epoch in range(1, EPOCHS_TEACHER + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
        scheduler.step()
        val_f1 = evaluate(model, val_loader)
        print(f'  [Ep {epoch:02d}] val_f1={val_f1:.2f}')
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({'state_dict': model.state_dict(), 'model_name': TEACHER_MODEL,
                        'class_names': classes, 'input_size': INPUT_SIZE,
                        'val_macro_f1': best_f1, 'epoch': epoch}, teacher_ckpt)
    print(f'[TEACHER] best val_f1={best_f1:.2f}')
    return teacher_ckpt


# ---------------- Stage 2: Student with KD ----------------
def kd_loss(student_logits, teacher_logits, labels, alpha=KD_ALPHA, T=KD_T):
    """Hinton-style KD loss."""
    # Hard label CE (with label smoothing for stability)
    hard_loss = F.cross_entropy(student_logits, labels, label_smoothing=LABEL_SMOOTHING)
    # Soft KD loss — KL of softmax / T
    log_p_s = F.log_softmax(student_logits / T, dim=-1)
    p_t = F.softmax(teacher_logits / T, dim=-1)
    soft_loss = F.kl_div(log_p_s, p_t, reduction='batchmean') * (T * T)
    return alpha * hard_loss + (1 - alpha) * soft_loss


def train_student_kd(teacher_ckpt):
    student_ckpt = KD_DIR / 'student_t12_128_kd_convnext.pth'
    print(f'[STUDENT-KD] Training {STUDENT_MODEL} for {EPOCHS_STUDENT} epochs (alpha={KD_ALPHA}, T={KD_T})')

    seed_everything(SEED)
    train_loader, val_loader, classes = make_loaders()

    # Load teacher (frozen)
    tckpt = torch.load(teacher_ckpt, map_location=DEVICE)
    teacher = timm.create_model(tckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES).to(DEVICE)
    teacher.load_state_dict(tckpt['state_dict'])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'[STUDENT-KD]  teacher loaded (val_f1={tckpt["val_macro_f1"]:.2f})')

    student = timm.create_model(STUDENT_MODEL, pretrained=True, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(student.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STUDENT, eta_min=LR * 0.01)

    best_f1 = 0
    for epoch in range(1, EPOCHS_STUDENT + 1):
        student.train()
        running_loss, running_hard, running_soft, n = 0.0, 0.0, 0.0, 0
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            # detailed loss breakdown
            hard = F.cross_entropy(s_logits, y, label_smoothing=LABEL_SMOOTHING)
            log_p_s = F.log_softmax(s_logits / KD_T, dim=-1)
            p_t = F.softmax(t_logits / KD_T, dim=-1)
            soft = F.kl_div(log_p_s, p_t, reduction='batchmean') * (KD_T * KD_T)
            loss = KD_ALPHA * hard + (1 - KD_ALPHA) * soft
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item(); running_hard += hard.item()
            running_soft += soft.item(); n += 1
        scheduler.step()
        val_f1 = evaluate(student, val_loader)
        print(f'  [Ep {epoch:02d}] loss={running_loss/n:.3f} '
              f'(hard={running_hard/n:.3f}, soft={running_soft/n:.3f}) val_f1={val_f1:.2f}')
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({'state_dict': student.state_dict(), 'model_name': STUDENT_MODEL,
                        'class_names': classes, 'input_size': INPUT_SIZE,
                        'val_macro_f1': best_f1, 'epoch': epoch,
                        'kd_alpha': KD_ALPHA, 'kd_T': KD_T,
                        'teacher_model': tckpt['model_name'],
                        'teacher_val_f1': tckpt['val_macro_f1']}, student_ckpt)
    print(f'[STUDENT-KD] best val_f1={best_f1:.2f}')
    return student_ckpt


# ---------------- Export ----------------
def reparameterize(model):
    n = 0
    for sub in model.modules():
        if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
            try: sub.reparameterize(); n += 1
            except Exception: pass
    return n


def export_onnx(ckpt_path, onnx_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = timm.create_model(ckpt['model_name'], pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    n_repar = reparameterize(model)
    sz = ckpt['input_size']
    dummy = torch.zeros(1, 3, sz, sz)
    with torch.inference_mode():
        torch.onnx.export(model, dummy, str(onnx_path),
                          input_names=['input'], output_names=['logits'],
                          dynamic_axes={'input': {0: 'B'}, 'logits': {0: 'B'}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(f'  exported {onnx_path}  (reparam {n_repar} modules)')


def main():
    print('=== Knowledge Distillation Pipeline ===')
    print(f'Teacher: {TEACHER_MODEL}')
    print(f'Student: {STUDENT_MODEL}')
    print(f'Input: {INPUT_SIZE}, Epochs: T={EPOCHS_TEACHER}/S={EPOCHS_STUDENT}')
    print(f'KD: alpha={KD_ALPHA}, T={KD_T}')
    print()

    t0 = time.time()
    teacher_ckpt = train_teacher()
    print(f'Stage 1 done: {(time.time()-t0)/60:.1f} min\n')

    t1 = time.time()
    student_ckpt = train_student_kd(teacher_ckpt)
    print(f'Stage 2 done: {(time.time()-t1)/60:.1f} min\n')

    # Export student to ONNX
    student_onnx = KD_DIR / 'student_t12_128_kd_convnext.onnx'
    export_onnx(student_ckpt, student_onnx)

    # Compare to non-KD baseline (existing t12_128 from speed_grid)
    baseline_onnx = ROOT / 'speed_grid' / 't12_128.onnx'
    if baseline_onnx.exists():
        import onnxruntime as ort
        baseline_sess = ort.InferenceSession(str(baseline_onnx), providers=['CPUExecutionProvider'])
        eval_tf = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        ds = datasets.ImageFolder(VAL_DIR, transform=eval_tf)
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        preds, labels = [], []
        for x, y in loader:
            preds.append(baseline_sess.run(None, {'input': x.numpy()})[0].argmax(axis=1))
            labels.append(y.numpy())
        baseline_f1 = f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100
        print(f'\nBaseline (no KD) val_f1: {baseline_f1:.2f}')

    print(f'\nTotal: {(time.time()-t0)/60:.1f} min')
    print(f'Artifacts in: {KD_DIR}')


if __name__ == '__main__':
    main()
