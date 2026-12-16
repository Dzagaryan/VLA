#!/bin/bash
# Run from the study root. Wait until all conditions have produced their episodes.
set -euo pipefail
source activate.sh
cd sim
export MUJOCO_GL=egl USE_TF=0
while true; do
    if python - <<'PY'
from pathlib import Path
import json
from diagnosis_audit import REQUIRED, read_design
from diagnosis_data import OUT
design=read_design()
counts={}
for name in REQUIRED:
    scenes=[design[p.stem] for p in (OUT/name).glob('*.npz') if p.stem in design]
    counts[name]=[sum(s['dataset']==d for s in scenes) for d in range(3)]
Path('diagnosis/coverage.json').write_text(json.dumps(counts,indent=2))
raise SystemExit(0 if all(value==[50,50,50] for value in counts.values()) else 1)
PY
    then
        python -u diagnosis_audit.py --complete
        exit
    fi
    sleep 45
done
