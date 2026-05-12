"""Run both notebooks end-to-end (30 epochs) and compare.

Executes the code cells of each .ipynb in-process, then prints a side-by-side
summary of best val Macro-F1 + CPU inference latency.
"""
import json
import time
from pathlib import Path

import nbformat


def run_notebook(path: Path) -> dict:
    nb = nbformat.read(path, as_version=4)
    code_cells = [c.source for c in nb.cells if c.cell_type == 'code']
    src = '\n\n'.join(code_cells)
    ns: dict = {'__name__': '__main__'}
    t0 = time.time()
    exec(compile(src, str(path), 'exec'), ns)
    elapsed = time.time() - t0
    # Pull telemetry out of the namespace
    return {
        'notebook': path.name,
        'wall_time_sec': elapsed,
        'best_val_macro_f1': float(ns.get('best_f1', float('nan'))),
        'inference_time_sec': float(ns.get('total', float('nan'))),
        'ms_per_img': float(ns.get('ms_per_img', float('nan'))),
        'penalty': float(ns.get('penalty', float('nan'))),
        'expected_score': float(ns.get('expected_score', float('nan'))),
        'history': ns.get('history', []),
        'model_name': ns.get('MODEL_NAME', '?'),
        'input_size': ns.get('INPUT_SIZE', 0),
    }


ROOT = Path('/home/jungwonchun/ml')
results = []
for nb_name in ['FastViT_T12.ipynb', 'MobileNetV4_M.ipynb']:
    print(f'\n========== {nb_name} ==========')
    r = run_notebook(ROOT / nb_name)
    results.append(r)
    print(f"-> wall_time={r['wall_time_sec']:.1f}s  "
          f"best_val_f1={r['best_val_macro_f1']:.2f}  "
          f"inference={r['inference_time_sec']:.3f}s")

print('\n\n========== BAKE-OFF SUMMARY ==========')
header = f"{'model':<45} {'val_f1':>8} {'infer_s':>9} {'ms/img':>8} {'penalty':>8} {'score':>8}"
print(header)
print('-' * len(header))
for r in results:
    print(f"{r['model_name']:<45} "
          f"{r['best_val_macro_f1']:>8.2f} "
          f"{r['inference_time_sec']:>9.3f} "
          f"{r['ms_per_img']:>8.2f} "
          f"{r['penalty']:>8.2f} "
          f"{r['expected_score']:>8.2f}")

# save full history for inspection
with open(ROOT / '_bakeoff_results.json', 'w') as f:
    json.dump([{k: v for k, v in r.items() if k != 'history'} | {'history': r['history']}
               for r in results], f, indent=2, default=str)
print('\nfull history → /home/jungwonchun/ml/_bakeoff_results.json')
