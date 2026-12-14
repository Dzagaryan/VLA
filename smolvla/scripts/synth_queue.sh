#!/bin/sh
# Synthetic re-layout experiment (one GPU). 1) rebuild the re-layout images; 2) core_2cam_synth: two-camera SmolVLA,
# balanced sampling as core_2cam_bal, wrist image black before the grasp, external image replaced by a re-layout
# image with p=0.6 where one exists; 3) control core_2cam_gate: the same without the re-layout images;
# (batch 32 x 10000 = the same 320k samples as 40 x 8000: another job holds 9 GB of the GPU)
# 4) both scored with eval_core.py --wrist_gate on val and test.
# usage: setsid -f sh scripts/synth_queue.sh
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
EV="taskset -c 240-255 venv/bin/python scripts/eval_core.py"
W2='{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
LORA_T='--peft.target_modules=model\.vlm_with_expert\.vlm\..*\.(q|k|v|o)_proj'
LORA_F='--peft.full_training_modules=[lm_expert,state_proj,action_in_proj,action_out_proj,action_time_mlp_in,action_time_mlp_out]'
echo "synth queue start $(date)" >> logs/synth_queue.log
# the re-layout images are built beforehand: venv/bin/python scripts/synth_build.py
train() {  # train <name> [synth]
  S=/storage/fish_vla/synth/relayout_ext; if [ "$2" = "synth" ]; then SR=0; else SR=1; fi  # control: same frames, real images
  BATCH=32 DATASET=things_v2 RENAME="$W2" REL_ACTIONS=1 AUG=light BALANCE=1 LAYOUT_W=1 WRIST_GATE=1 SYNTH=$S SYNTH_REAL=$SR \
    sh scripts/train_smolvla.sh $1 10000 --peft.method_type=LORA --peft.r=16 "$LORA_T" "$LORA_F" > logs/$1.log 2>&1
  grep -q "End of training" logs/$1.log && echo "$1 trained $(date)" >> logs/synth_queue.log || echo "$1 FAILED $(date)" >> logs/synth_queue.log
}
evalg() {  # evalg <name>
  C=runs/$1/checkpoints/last/pretrained_model
  $EV --ckpt $C --split val --template 0 --wrist_gate --out runs/$1/core_val_t0.json > logs/core_$1_val_t0.log 2>&1
  $EV --ckpt $C --split test --template 0 --wrist_gate --out runs/$1/core_test_t0.json > logs/core_$1_test_t0.log 2>&1
  echo "$1 evaluated $(date)" >> logs/synth_queue.log
}
train core_2cam_synth synth; evalg core_2cam_synth
train core_2cam_gate; evalg core_2cam_gate
echo "SYNTH_QUEUE_DONE $(date)" >> logs/synth_queue.log
