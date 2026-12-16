#!/bin/bash
# Evaluate the unmodified model and each epoch checkpoint on the same scenes of all three experiments.
# Usage from the study folder: ./sim/conditions.sh [conditions...]    default: base ep1 ep2 ep3
set -euo pipefail
source activate.sh
cd sim
export MUJOCO_GL=egl USE_TF=0
for condition in ${@:-base ep1 ep2 ep3}; do
    echo "== rollouts $condition"
    for ds in 0 1 2; do
        python -u sweep.py "$ds" "$condition"
        python -u extra.py "$ds" guided 18 0 "$condition"
        python -u extra.py "$ds" near 12 0 "$condition"
    done
done
for condition in ${@:-base ep1 ep2 ep3}; do
    for mode in trials adapted guided near; do
        echo "== verification $mode-$condition"
        python -u metrics.py "$mode-$condition" > "check_$mode-$condition.log" 2>&1
    done
done
python -u compare.py
echo CONDITIONS_COMPLETE
