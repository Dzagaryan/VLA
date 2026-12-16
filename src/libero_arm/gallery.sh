#!/bin/bash
set -euo pipefail
source activate.sh
cd sim
export MUJOCO_GL=egl USE_TF=0
for ds in 0 1 2; do
    python -u readout.py "$ds" --gallery
done
echo GALLERY_COMPLETE
