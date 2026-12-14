#!/bin/sh
# Core metrics for the best checkpoint of a things_v2 run (lowest val joints_deg@50):
#   val split, training wording (all parts); train scenes with counterfactual commands (part A only).
# usage: sh scripts/eval_run.sh <run>
cd /storage/fish_vla
RUN=$1
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
B=$(venv/bin/python -c "
import glob, json, os
ev = glob.glob('runs/$RUN/checkpoints/[0-9]*/eval_val.json')
print(os.path.dirname(min(ev, key=lambda f: json.load(open(f))['policy']['joints_deg@50'])))")
echo "$RUN best $B" >> logs/eval_run.log
[ -f runs/$RUN/core_val_t0.json ] || taskset -c 240-255 venv/bin/python scripts/eval_core.py --ckpt $B/pretrained_model --split val --template 0 --out runs/$RUN/core_val_t0.json > logs/core_${RUN}_val_t0.log 2>&1
taskset -c 240-255 venv/bin/python scripts/eval_core.py --ckpt $B/pretrained_model --split train --template 0 --skip B --out runs/$RUN/core_train_A.json > logs/core_${RUN}_train_A.log 2>&1
echo "$RUN evaluated" >> logs/eval_run.log
