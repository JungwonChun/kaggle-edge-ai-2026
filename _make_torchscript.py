"""Trace fine-tuned FastViT-T12 to TorchScript for portable Kaggle inference.

Output: best_fastvit_t12_traced.pt — loadable via torch.jit.load() with no timm dependency.
"""
import time, json
from pathlib import Path
import numpy as np

import torch
import timm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

ROOT = Path('/home/jungwonchun/ml')
CKPT = ROOT / 'best_fastvit_t12.pth'
OUT = ROOT / 'best_fastvit_t12_traced.pt'

# Load + reparameterize
ckpt = torch.load(CKPT, map_location='cpu')
model = timm.create_model(ckpt['model_name'], pretrained=False, num_classes=len(ckpt['class_names']))
model.load_state_dict(ckpt['state_dict'])
model.eval()
n = 0
for sub in model.modules():
    if hasattr(sub, 'reparameterize') and callable(getattr(sub, 'reparameterize')):
        try: sub.reparameterize(); n += 1
        except Exception: pass
print(f'reparameterized {n} submodules  (val_macro_f1={ckpt["val_macro_f1"]:.2f})')

# Trace
INPUT_SIZE = 192
example = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
with torch.inference_mode():
    traced = torch.jit.trace(model, example, strict=False)
traced.save(str(OUT))
print(f'saved TorchScript: {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)')

# Sanity — accuracy + speed of traced model
torch.set_num_threads(2)
loaded = torch.jit.load(str(OUT))
loaded.eval()

# accuracy
eval_tf = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
val_ds = datasets.ImageFolder(str(ROOT / 'data/competition_dataset/NEU-DET_open/validation/images'), transform=eval_tf)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
preds, labels = [], []
with torch.inference_mode():
    for x, y in val_loader:
        out = loaded(x)
        preds.append(out.argmax(dim=1).numpy()); labels.append(y.numpy())
val_f1 = f1_score(np.concatenate(labels), np.concatenate(preds), average='macro') * 100
print(f'TorchScript val Macro-F1: {val_f1:.2f}')

# speed (180 imgs)
inputs = [torch.zeros(min(32, 180 - i * 32), 3, INPUT_SIZE, INPUT_SIZE) for i in range(6)]
with torch.inference_mode():
    _ = loaded(inputs[0]); _ = loaded(inputs[0])  # warm
    times = []
    for _ in range(3):
        t = time.perf_counter()
        for b in inputs:
            _ = loaded(b)
        times.append(time.perf_counter() - t)
best = min(times)
print(f'TorchScript CPU 180 imgs: {best:.3f}s  ({best*1000/180:.2f} ms/img)')
print(f'Penalty (TA rule): {max(0, (best-1)*2.5):.2f} pt')
