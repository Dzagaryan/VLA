#!/bin/sh
# Night queue v7 (Fable review 9): after v6, the test split for core_wrist_b40_s2, the second wrist seed.
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
T0=$(date +%s)
while ! grep -qE "night queue v6 done" logs/night.log; do
  sleep 60; [ $(( $(date +%s) - T0 )) -gt 18000 ] && { echo "v7 timeout $(date)" >> logs/night.log; exit 1; }
done
R=core_wrist_b40_s2
[ -d runs/$R/checkpoints/last ] && taskset -c 240-255 venv/bin/python scripts/eval_core.py --ckpt runs/$R/checkpoints/last/pretrained_model \
  --split test --template 0 --out runs/$R/core_test_t0.json > logs/core_${R}_test_t0.log 2>&1
chown -R 4200401:4200401 runs logs
echo "night queue v7 done $(date)" >> logs/night.log
