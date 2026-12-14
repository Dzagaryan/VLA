#!/bin/sh
# Input ablations on the validation split, place error (B) only: black external image, black wrist image, both black, empty text.
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
EV="taskset -c 240-255 venv/bin/python scripts/eval_core.py"
for R in core_2cam core_2cam_s2; do for A in black_ext black_wrist black_both empty_text; do
  $EV --ckpt runs/$R/checkpoints/last/pretrained_model --split val --template 0 --skip A,C --ablate $A --out runs/$R/core_val_abl_$A.json > logs/abl_${R}_$A.log 2>&1
done; done
for R in core_wrist_b40 core_wrist_b40_s2; do for A in black_wrist empty_text; do
  $EV --ckpt runs/$R/checkpoints/last/pretrained_model --split val --template 0 --skip A,C --ablate $A --out runs/$R/core_val_abl_$A.json > logs/abl_${R}_$A.log 2>&1
done; done
echo "ablations done $(date)" >> logs/night.log
