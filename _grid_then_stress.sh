#!/bin/bash
# Wait for grid runner to finish (grid_summary.md exists), then run stress eval.
# Already-running grid_runner started independently — this script just waits + chains.

PYTHON="/home/jungwonchun/miniforge3/envs/ml-edge/bin/python"
GRID_DIR="/home/jungwonchun/ml/grid_models"
SUMMARY="${GRID_DIR}/grid_summary.md"

echo "[$(date +%H:%M:%S)] waiting for grid runner to finish..."
while [ ! -f "${SUMMARY}" ]; do
  # show progress
  N_DONE=$(ls -1 "${GRID_DIR}"/*.json 2>/dev/null | grep -v summary | wc -l)
  echo "[$(date +%H:%M:%S)]   progress: ${N_DONE}/16 cells done"
  sleep 60
done

echo
echo "[$(date +%H:%M:%S)] grid finished. starting stress evaluation..."
"${PYTHON}" /home/jungwonchun/ml/_stress_eval.py
echo
echo "[$(date +%H:%M:%S)] all done."
