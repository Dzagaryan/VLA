#!/bin/bash
set -euo pipefail
source activate.sh
cd sim
while ! grep -q SERIES_COMPLETE series.log; do tmux has-session -t piper_eval || exit 1; sleep 4; done
python -u metrics.py trials >check_trials.log 2>&1
while ! grep -q GALLERY_COMPLETE gallery.log; do tmux has-session -t piper_gallery || exit 1; sleep 4; done
python -u metrics.py gallery >check_gallery.log 2>&1
python -u metrics.py guided >check_guided.log 2>&1
while ! grep -q ADDITIONAL_COMPLETE additional.log; do tmux has-session -t piper_other || exit 1; sleep 4; done
python -u metrics.py near >check_near.log 2>&1
echo VERIFIED_ALL
