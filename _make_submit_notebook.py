"""Generate Kaggle submission notebook for FastViT-T12.

Produces submit_fastvit_t12.ipynb — inference-only, ONNX Runtime, Kaggle-compatible.
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path('/home/jungwonchun/ml')


def md(t): return nbf.v4.new_markdown_cell(t.lstrip('\n'))
def code(t): return nbf.v4.new_code_cell(t.lstrip('\n'))


TITLE = """\
# 🚀 FastViT-T12 — Kaggle Submission Notebook

**2026 Edge AI Challenge — NEU-DET 6-class steel surface defect classification**

본 노트북은 **추론 전용**이다. 학습은 별도 노트북([FastViT_T12.ipynb](FastViT_T12.ipynb))에서 GPU로 마쳤고, 그 결과를 ONNX(fp32)로 export해 Kaggle Dataset에 올린 뒤 여기서 로드한다.

## Kaggle 환경 요구
- **Accelerator: None (CPU)** — 룰 강제
- **Internet: OFF** — 룰 강제
- **Add Data**: 대회 데이터 + 본인의 fastvit-t12 가중치 dataset
- **Save Version (commit)**으로 실행해 submission.csv 생성 → 우상단 "Submit to Competition" 클릭

## 채점 규정
- 점수 = `max(0, Macro_F1 × 100 − max(0, (T − 1) × 2.5))`  *(TA 강화 룰)*
- 1초 budget / 2.5pt-per-sec 페널티 / 30초 이상 시 DQ
- 시간 측정 구간은 **추론 루프만** (모델 로드/warm-up은 측정 밖)
"""


SETUP_CELL = """\
import os, sys, time, glob, zipfile, subprocess
import numpy as np
import pandas as pd
from PIL import Image

IS_KAGGLE = os.path.isdir('/kaggle/input')

# ===== Kaggle: onnxruntime 오프라인 설치 =====
if IS_KAGGLE:
    # Diagnostic dump — show all top-level dirs and counts (no depth limit on dirs, file count summary)
    print('=== /kaggle/input top-level entries ===')
    for entry in sorted(os.listdir('/kaggle/input')):
        full = os.path.join('/kaggle/input', entry)
        if os.path.isdir(full):
            n = sum(1 for _ in os.walk(full))
            print(f'  DIR  {full}  ({n} subdirs walked)')
        else:
            print(f'  FILE {full}  ({os.path.getsize(full)} B)')
    print('=== sample non-image files (.onnx/.whl/.zip/.csv) ===')
    for root, dirs, files in os.walk('/kaggle/input'):
        for f in files:
            if f.endswith(('.onnx', '.whl', '.zip', '.csv')):
                full = os.path.join(root, f)
                try: sz = os.path.getsize(full)
                except OSError: sz = -1
                print(f'  {full}  ({sz} B)')
    print('=== sample image files (first 5 .jpg under each /kaggle/input/* dir) ===')
    for top in sorted(os.listdir('/kaggle/input')):
        top_full = os.path.join('/kaggle/input', top)
        if not os.path.isdir(top_full): continue
        n = 0
        for root, dirs, files in os.walk(top_full):
            for f in files:
                if f.lower().endswith('.jpg'):
                    print(f'  {os.path.join(root, f)}')
                    n += 1
                    if n >= 5: break
            if n >= 5: break
    print('=== end dump ===')

    # Find any directory or zip that holds .whl files
    whl_files = (sorted(glob.glob('/kaggle/input/**/*.whl', recursive=True)))
    zip_files = (sorted(glob.glob('/kaggle/input/**/wheels.zip', recursive=True)))

    wheels_dir = '/tmp/wheels'
    os.makedirs(wheels_dir, exist_ok=True)

    if whl_files:
        # already-extracted wheels — symlink/copy them to wheels_dir
        import shutil
        for w in whl_files:
            dest = os.path.join(wheels_dir, os.path.basename(w))
            if not os.path.exists(dest):
                shutil.copy(w, dest)
        print(f'collected {len(whl_files)} wheels from /kaggle/input/**')
    elif zip_files:
        with zipfile.ZipFile(zip_files[0]) as zf:
            zf.extractall(wheels_dir)
        print(f'extracted {zip_files[0]} → {wheels_dir}')
    else:
        raise RuntimeError('No wheels found in /kaggle/input — attach the dataset that contains wheels')

    # Install offline — try onnxruntime-openvino first (provides both CPU + OpenVINO EPs)
    package_to_install = 'onnxruntime-openvino' if any(
        'openvino' in os.path.basename(w).lower() for w in whl_files
    ) else 'onnxruntime'
    print(f'installing: {package_to_install}')
    cp = subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-index',
         '--find-links', wheels_dir, package_to_install],
        capture_output=True, text=True
    )
    print('PIP STDOUT:', cp.stdout[-1500:] if cp.stdout else '(empty)')
    print('PIP STDERR:', cp.stderr[-1000:] if cp.stderr else '(empty)')
    cp.check_returncode()

import onnxruntime as ort
print(f'onnxruntime {ort.__version__}')
print(f'available providers: {ort.get_available_providers()}')

# ===== 경로 자동 감지 =====

if IS_KAGGLE:
    # 대회 데이터 루트 자동 검색 (Kaggle 경로: /kaggle/input/competitions/<slug>/ )
    comp_dirs = (glob.glob('/kaggle/input/competitions/*') +
                 glob.glob('/kaggle/input/2026-*'))   # 옛 경로 호환
    COMP_ROOT = next((d for d in comp_dirs if 'machine-learning' in d.lower()), None)
    if COMP_ROOT is None:
        COMP_ROOT = comp_dirs[0] if comp_dirs else '/kaggle/input'
    print(f'COMP_ROOT detected: {COMP_ROOT}')

    # Test 이미지 후보 — 공식 mount 경로 우선
    # 진단 결과 (jungwonchun/edge-ai-diagnostic-find-hidden-test-path):
    #   /kaggle/input/competitions/.../test/test/images/  → 180장 진짜 hidden test (test_NNN.jpg)
    #   /kaggle/input/competitions/.../competition_dataset/NEU-DET_open/test/images/  → 12장 dummy
    # 따라서 test/test/images 를 1순위로 두고, 다른 후보는 fallback.
    TEST_CANDIDATES = [
        f'{COMP_ROOT}/test/test/images',                               # ← 진짜 hidden test 180
        f'{COMP_ROOT}/test/images',
        f'{COMP_ROOT}/competition_dataset/NEU-DET_open/test/images',  # dummy 12 (fallback)
    ] + sorted(glob.glob('/kaggle/input/datasets/*/test_images'))     # bundle (잉여)

    def _count_jpg(d):
        try:
            return sum(
                1 for _r, _ds, _fs in os.walk(d)
                for f in _fs if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            )
        except Exception:
            return 0

    # 존재하는 디렉토리만 + jpg 개수 많은 순 정렬 (동률 시 원래 순서 보존 → 공식 경로 우선)
    TEST_CANDIDATES = sorted(
        [(p, _count_jpg(p)) for p in TEST_CANDIDATES if os.path.isdir(p)],
        key=lambda x: -x[1],
    )
    print(f'test dir candidates (sorted by jpg count):')
    for p, n in TEST_CANDIDATES[:5]:
        print(f'  {p}  ({n} jpg)')
    TEST_CANDIDATES = [p for p, _ in TEST_CANDIDATES]

    ONNX_CANDIDATES = sorted(glob.glob('/kaggle/input/**/*.onnx', recursive=True))
    SUBMISSION_PATH = '/kaggle/working/submission.csv'
else:
    # 로컬 dev 환경 (이 노트북 자체를 sanity check할 때)
    TEST_CANDIDATES = [
        '/home/jungwonchun/ml/data/test/test/images',                                # 180 flat
        '/home/jungwonchun/ml/data/competition_dataset/NEU-DET_open/test/images',     # 12 class-folder
    ]
    ONNX_CANDIDATES = ['/home/jungwonchun/ml/best_fastvit_t12_fp32.onnx']
    SUBMISSION_PATH = '/home/jungwonchun/ml/submission.csv'

TEST_DIR = next((p for p in TEST_CANDIDATES if os.path.isdir(p)), None)
ONNX_PATH = next((p for p in ONNX_CANDIDATES if os.path.isfile(p)), None)
assert TEST_DIR is not None, f'test dir not found in: {TEST_CANDIDATES}'
assert ONNX_PATH is not None, f'ONNX weight not found in: {ONNX_CANDIDATES}'

print(f'IS_KAGGLE = {IS_KAGGLE}')
print(f'TEST_DIR  = {TEST_DIR}')
print(f'ONNX_PATH = {ONNX_PATH}')
print(f'SUB_PATH  = {SUBMISSION_PATH}')
"""


SESSION_CELL = """\
# ===== ONNX Runtime 세션 (단일 t12_128 모델, threads=4) =====
INPUT_SIZE = 128    # v25 T12_128 aug_neudet (hidden F1 0.9723 known)
BATCH = 32

so = ort.SessionOptions()
so.intra_op_num_threads = 4   # threads 2→4로 추가 단축 (Kaggle 4-core 가정)
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# 모든 ONNX 검색 (앙상블)
if IS_KAGGLE:
    ENSEMBLE_PATHS = sorted(glob.glob('/kaggle/input/**/*.onnx', recursive=True))
else:
    # 로컬 검증용 — 우리가 dataset에 올릴 ONNX 그대로
    ENSEMBLE_PATHS = sorted(glob.glob('/home/jungwonchun/ml/_kaggle_weights/*.onnx'))
print(f'ensemble: {len(ENSEMBLE_PATHS)} models')
for p in ENSEMBLE_PATHS:
    print(f'  {p}')

# 진단 결과 (Kaggle = AMD EPYC 7B12, AVX-512 없음): OpenVINO가 오히려 더 느림.
# CPU EP만 강제 사용. (OpenVINO 가용 여부와 무관)
PROVIDERS = ['CPUExecutionProvider']
print('forcing CPU EP (Kaggle AMD CPU has no AVX-512, OpenVINO slower)')

sessions = []
for p in ENSEMBLE_PATHS:
    s = ort.InferenceSession(p, so, providers=PROVIDERS)
    sessions.append(s)
input_name = sessions[0].get_inputs()[0].name
print(f'session providers: {sessions[0].get_providers()}')

# 클래스 인덱스 (ImageFolder 알파벳 순)
CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface',
               'rolled-in_scale', 'scratches']

# Warm-up — 측정 밖
for s in sessions:
    _ = s.run(None, {input_name: np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)})
    _ = s.run(None, {input_name: np.zeros((BATCH, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)})
print(f'session ready  input={input_name}  ensemble_size={len(sessions)}')
"""


DISCOVER_CELL = """\
# ===== 테스트 파일 수집 + Id 정책 =====
# Code Competition 동작 (공식 문서):
#   1) commit 시 dummy 데이터(12장)에서 노트북 실행
#   2) submit 시 hidden test(180장)로 swap한 뒤 노트북 재실행
#   3) 재실행 결과의 submission.csv가 채점됨
# 단, commit 출력이 invalid format이면 grader가 즉시 reject (재실행도 안 함).
# 따라서 dev/eval 모두에서 valid 180-row CSV를 만들어야 함.
EXPECTED_ROW_COUNT = 180   # 공식 Submit 다이얼로그가 명시: 180행 필요

test_files = []
for root, dirs, files in os.walk(TEST_DIR):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            test_files.append(os.path.join(root, f))
test_files.sort(key=lambda p: os.path.basename(p))

# Id로 사용할 키 — basename. flat hidden test (test_NNN.jpg)에선 충분.
# (이 노트북이 진짜 hidden test에서 재실행될 때 flat 구조 가정.)
print(f'discovered {len(test_files)} test images')
print(f'first 3 basenames: {[os.path.basename(p) for p in test_files[:3]]}')

IS_EVAL_MODE = (len(test_files) >= EXPECTED_ROW_COUNT)
print(f'IS_EVAL_MODE = {IS_EVAL_MODE}  (>= {EXPECTED_ROW_COUNT} files = real hidden test)')
"""


PREPROCESS_CELL = """\
# ===== 전처리 함수 (torchvision Resize+ToTensor+Normalize와 정확히 동치) =====
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(path: str) -> np.ndarray:
    img = Image.open(path).convert('RGB').resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)  # HWC -> CHW
"""


INFER_MD = """\
## ⏱️ 추론 시간 측정

베이스라인 노트북과 동일한 측정 패턴:
- **타이머 시작 전**: 모델 로드, 세션 생성, warm-up
- **타이머 안**: 이미지 로드 + 전처리 + forward + argmax
- **타이머 종료 후**: CSV 저장

베이스라인의 `for images, names in test_loader:` 루프가 PIL→Tensor→Normalize를 lazy하게 측정 안에서 수행하므로, 우리 코드도 동일하게 PIL 로드부터 측정 안에 둔다.
"""


INFER_CELL = """\
# 앙상블 추론 — 각 batch마다 모든 모델 logit 평균 후 argmax
preds_by_id = {}
batch_arrays = []
batch_ids = []

print(f'inference start ({len(test_files)} images, batch={BATCH}, ensemble={len(sessions)})')
start = time.time()

def _ensemble_predict(inp_np):
    logits_sum = None
    for s in sessions:
        out = s.run(None, {input_name: inp_np})[0]
        logits_sum = out if logits_sum is None else logits_sum + out
    avg = logits_sum / len(sessions)
    return avg.argmax(axis=1)

for path in test_files:
    arr = preprocess(path)
    batch_arrays.append(arr)
    batch_ids.append(os.path.basename(path))
    if len(batch_arrays) == BATCH:
        inp = np.stack(batch_arrays, axis=0)
        preds = _ensemble_predict(inp)
        for bid, p in zip(batch_ids, preds):
            preds_by_id[bid] = int(p)
        batch_arrays.clear(); batch_ids.clear()
if batch_arrays:
    inp = np.stack(batch_arrays, axis=0)
    preds = _ensemble_predict(inp)
    for bid, p in zip(batch_ids, preds):
        preds_by_id[bid] = int(p)

elapsed = time.time() - start
ms_per_img = elapsed * 1000 / max(len(test_files), 1)
penalty = max(0.0, (elapsed - 60.0) * 0.2)   # Kaggle 공식 룰
print(f'inference time: {elapsed:.3f} s  ({ms_per_img:.2f} ms/img)')
print(f'penalty (Kaggle 60s rule): {penalty:.2f} pt')
print(f'unique IDs predicted: {len(preds_by_id)}')
"""


SUBMIT_CELL = """\
# ===== submission.csv — 항상 EXPECTED_ROW_COUNT 행, unique ID, no null =====
# Kaggle Code Competition 동작:
#   - commit 출력이 valid format이어야 grader가 받아들임 → eval 단계에서 hidden test로 재실행
#   - eval 재실행 시점에 hidden test 180장 swap → 노트북이 그걸 추론 → 진짜 점수 채점
# 따라서 dev/eval 양쪽에서 항상 동일한 schema의 CSV가 나오도록 설계.

from collections import Counter

# 표준 Id 양식 (공식 Evaluation 페이지 예시 참조: test_001.jpg ... test_180.jpg)
expected_ids = [f'test_{i:03d}.jpg' for i in range(1, EXPECTED_ROW_COUNT + 1)]

if IS_EVAL_MODE:
    # 진짜 hidden test 환경 — 발견된 basename으로 매핑
    rows_expected = []
    rows_predicted = []
    matched, unmatched = 0, 0
    for eid in expected_ids:
        rows_expected.append(eid)
        if eid in preds_by_id:
            rows_predicted.append(preds_by_id[eid])
            matched += 1
        else:
            rows_predicted.append(0)
            unmatched += 1
    print(f'EVAL match: {matched} / unmatched: {unmatched}')
    if unmatched > 0 and len(preds_by_id) >= EXPECTED_ROW_COUNT:
        # ID 형식이 다른 경우(예: hidden test가 다른 naming) — 발견된 ID 그대로 사용
        rows_expected = sorted(preds_by_id.keys())[:EXPECTED_ROW_COUNT]
        rows_predicted = [preds_by_id[i] for i in rows_expected]
        print(f'fallback: using actual basenames as IDs (first 3: {rows_expected[:3]})')
else:
    # DEV (commit) 모드: dummy 12장만 보임. valid format 만들기 위한 placeholder.
    if preds_by_id:
        most_common = Counter(preds_by_id.values()).most_common(1)[0][0]
    else:
        most_common = 0
    rows_expected = expected_ids
    rows_predicted = [most_common] * EXPECTED_ROW_COUNT
    print(f'DEV mode: padding {EXPECTED_ROW_COUNT} rows with class={most_common}')

# 모든 행에 동일한 inference_time_sec broadcast (null values 회피)
sub = pd.DataFrame({
    'Id': rows_expected,
    'Expected': rows_predicted,
    'inference_time_sec': round(elapsed, 4),
})

# 안전 검증 — invalid format이면 즉시 fail
assert len(sub) == EXPECTED_ROW_COUNT, f'row count {len(sub)} != {EXPECTED_ROW_COUNT}'
assert sub['Id'].is_unique, 'duplicate IDs detected'
assert sub.isnull().sum().sum() == 0, 'null values detected'

sub.to_csv(SUBMISSION_PATH, index=False)
print(f'submission saved: {SUBMISSION_PATH}  rows={len(sub)}')
print(f'class distribution:')
print(sub['Expected'].value_counts().sort_index())
sub.head()
"""


nb = nbf.v4.new_notebook()
nb.cells = [
    md(TITLE),
    md('## 1. 환경/경로 자동 감지'),
    code(SETUP_CELL),
    md('## 2. ONNX Runtime 세션 + warm-up'),
    code(SESSION_CELL),
    md('## 3. 테스트 이미지 탐색'),
    code(DISCOVER_CELL),
    md('## 4. 전처리 함수'),
    code(PREPROCESS_CELL),
    md('## 5. 추론 (시간 측정)'),
    md(INFER_MD),
    code(INFER_CELL),
    md('## 6. 제출 CSV 생성'),
    code(SUBMIT_CELL),
]
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.11'},
}

out = ROOT / 'submit_fastvit_t12.ipynb'
nbf.write(nb, out)
print(f'wrote {out}')
