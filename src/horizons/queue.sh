#!/usr/bin/env bash
# Launch only once, from the study root, with the PID of the current embedding process.
set -euo pipefail
source activate.sh
exec >> horizons/queue.log 2>&1
echo "Waiting for embedding PID $1"
while kill -0 "$1" 2>/dev/null; do sleep 5; done
grep -q 'FEATURES_COMPLETE 5780' horizons/features.log
echo "Crossfit $(date -Is)"
if python -u horizons/crossfit.py > horizons/crossfit.log 2>&1; then
    echo 'CROSSFIT_DONE'
else
    echo 'CROSSFIT_FAILED'
fi
echo "Native training $(date -Is)"
bash horizons/native.sh > horizons/native.log 2>&1
echo "DONE $(date -Is)"
