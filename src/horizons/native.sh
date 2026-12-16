#!/usr/bin/env bash
# Launch from the study root using bash horizons/native.sh after embedding.
set -euo pipefail
source activate.sh
test -s horizons/labels.npz
test ! -e runs/horizon-500-all
python -u horizons/native.py train
python -u horizons/native.py evaluate
