#!/bin/sh
# Team comparison metrics (eval_compare.py) for the four core things_v2 runs, val and test, best checkpoint as in eval_run.sh
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
for RUN in core_2cam core_2cam_s2 core_wrist_b40 core_wrist_b40_s2; do
B=$(venv/bin/python -c "
import glob, json, os
ev = glob.glob('runs/$RUN/checkpoints/[0-9]*/eval_val.json')
print(os.path.dirname(min(ev, key=lambda f: json.load(open(f))['policy']['joints_deg@50'])))")
for SP in val test; do
taskset -c 240-255 venv/bin/python scripts/eval_compare.py --ckpt $B/pretrained_model --split $SP --stride 2 --out runs/$RUN/compare_$SP.json > logs/compare_${RUN}_$SP.log 2>&1
echo "$RUN $SP $B done" >> logs/compare_core.log
done; done
echo COMPARE_CORE_DONE >> logs/compare_core.log
