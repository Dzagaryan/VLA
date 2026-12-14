#!/bin/sh
# After run_core_v2.sh: core metrics (eval_core.py) for the best checkpoint of each core run
# (best = lowest val joints_deg@50, the same rule as stage 0). Val split with the training wording (template 0)
# and the held-out wording (template 3); the "shifted" camera split for the place metrics. Test split is NOT run here.
# usage: sh scripts/final_core.sh
cd /storage/fish_vla
until grep -q "core queue done" logs/run_core_v2.log 2>/dev/null; do sleep 60; done
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
for RUN in core_wrist core_2cam; do
  B=$(venv/bin/python -c "
import glob, json, os
ev = glob.glob('runs/$RUN/checkpoints/[0-9]*/eval_val.json')
print(os.path.dirname(min(ev, key=lambda f: json.load(open(f))['policy']['joints_deg@50'])))")
  echo "$RUN best $B" >> logs/final_core.log
  taskset -c 240-255 venv/bin/python scripts/eval_core.py --ckpt $B/pretrained_model --split val --template 0 --out runs/$RUN/core_val_t0.json > logs/core_${RUN}_val_t0.log 2>&1
  taskset -c 240-255 venv/bin/python scripts/eval_core.py --ckpt $B/pretrained_model --split val --template 3 --skip B --out runs/$RUN/core_val_t3.json > logs/core_${RUN}_val_t3.log 2>&1
  taskset -c 240-255 venv/bin/python scripts/eval_core.py --ckpt $B/pretrained_model --split shifted --template 0 --skip A --out runs/$RUN/core_shifted.json > logs/core_${RUN}_shifted.log 2>&1
  echo "$RUN done" >> logs/final_core.log
done
chown -R 4200401:4200401 runs logs
echo "final core done" >> logs/final_core.log
