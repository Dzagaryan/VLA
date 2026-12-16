#!/bin/bash
set -euo pipefail
source activate.sh
cd sim
export MUJOCO_GL=egl USE_TF=0
for ds in 0 1 2; do
    python -u extra.py "$ds" guided 18 0
done
for ds in 0 1 2; do
    python -u extra.py "$ds" near 12 0
done
echo ADDITIONAL_COMPLETE
