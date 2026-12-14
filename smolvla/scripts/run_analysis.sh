#!/bin/sh
# Pick the best checkpoint of a run by val plan error (mean over 50 steps) and run the analyses on it.
# usage: sh scripts/run_analysis.sh <run_name>
cd /storage/fish_vla
RUN=$1
until grep -q "^done" runs/$RUN/val_log.txt 2>/dev/null; do sleep 30; done
BEST=$(venv/bin/python -c "
import json,glob,os
best=min(glob.glob('runs/$RUN/checkpoints/[0-9]*/eval_val.json'), key=lambda f: json.load(open(f))['policy']['joints_deg@50'])
print(os.path.dirname(best))")
echo "best checkpoint: $BEST" > runs/$RUN/best.txt
export HF_HOME=/storage/fish_vla/.cache/hf OMP_NUM_THREADS=2 TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
for MODE in ablate replan; do
  taskset -c 240-255 venv/bin/python scripts/analyze.py --ckpt $BEST/pretrained_model --mode $MODE --split val \
    > runs/$RUN/analysis_$MODE.log 2>&1
done
echo done >> runs/$RUN/best.txt
