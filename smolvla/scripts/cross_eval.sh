#!/bin/sh
# Cross check: a SmolVLA model trained on one team split, scored on another split's test recordings.
# Baselines (constants) come from the target split's train recordings. Two-camera models are not scored on
# the old fish scenes (no usable external camera there).
cd /storage/fish_vla
export HF_HOME=/storage/fish_vla/.cache/hf TOKENIZERS_PARALLELISM=false TORCH_THREADS=2
L=logs/cross.log; mkdir -p runs/cross
for PAIR in common:paired-wrist common:all-objects paired-wrist:common paired-wrist:all-objects paired-both:all-objects all-objects:paired-both; do
  SRC=${PAIR%%:*}; TGT=${PAIR##*:}
  CK=$(grep "team_$SRC done best=" logs/team.log | sed 's/.*best=\([^ ]*\).*/\1/')
  echo "$SRC -> $TGT start $(date)" >> $L
  DATASET_ROOT=/storage/fish_vla/lerobot/team_$TGT taskset -c 240-255 venv/bin/python scripts/eval_compare.py \
    --ckpt $CK/pretrained_model --split test --stride 1 --out runs/cross/${SRC}__${TGT}.json > logs/cross_${SRC}__${TGT}.log 2>&1 \
    && echo "$SRC -> $TGT done $(date)" >> $L || echo "$SRC -> $TGT FAILED $(date)" >> $L
done
echo CROSS_DONE >> $L
chown -R 4200401:4200401 runs/cross logs 2>/dev/null
