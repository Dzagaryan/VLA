#!/bin/sh
# Inference-only check after the Fable review of v2: command test on the synthetic TRAIN frames too, plus the
# spread of plan ends between commands (does the text move the plan at all?).
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
SE="taskset -c 240-255 venv/bin/python scripts/synth_eval.py"
S2=/storage/fish_vla/synth/relayout2_ext
L=logs/synth_queue.log
for R in core_2cam_bal_synth2 core_2cam_bal_ctrl2 core_2cam_bal; do
  $SE --synth $S2 --splits train,val,test --ckpt runs/$R/checkpoints/last/pretrained_model --out runs/$R/synth2_cmd_all.json > logs/synth2_all_$R.log 2>&1
  echo "$R check done $(date)" >> $L
done
echo "SYNTH_V2_CHECK_DONE $(date)" >> $L
