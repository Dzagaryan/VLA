#!/bin/bash
set -euo pipefail
source activate.sh
cd sim
export MUJOCO_GL=egl
for ds in 0 1 2; do
    python -u rollout.py "$ds"
done
echo SERIES_COMPLETE
