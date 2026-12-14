#!/bin/sh
# Fine-tune core_2cam_bal on the synthetic re-layout mix (2500 steps, batch 40), then score it with the wrist gate.
# Also scores core_2cam_bal itself with the wrist gate (eval only) as a reference.
# usage: setsid -f sh scripts/synth_ft.sh
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
EV="taskset -c 240-255 venv/bin/python scripts/eval_core.py"
W2='{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
N=core_2cam_bal_synth
echo "synth ft start $(date)" >> logs/synth_queue.log
POLICY_SRC="--policy.path=/storage/fish_vla/runs/core_2cam_bal/checkpoints/last/pretrained_model" PEFT_TRAINABLE=1 \
BATCH=40 DATASET=things_v2 RENAME="$W2" REL_ACTIONS=1 AUG=light BALANCE=1 LAYOUT_W=1 WRIST_GATE=1 \
SYNTH=/storage/fish_vla/synth/relayout_ext SYNTH_REAL=0 sh scripts/train_smolvla.sh $N 2500 > logs/$N.log 2>&1
grep -q "End of training" logs/$N.log && echo "$N trained $(date)" >> logs/synth_queue.log || { echo "$N FAILED $(date)" >> logs/synth_queue.log; exit 1; }
for R in $N core_2cam_bal; do
  C=runs/$R/checkpoints/last/pretrained_model
  for S in val test; do
    $EV --ckpt $C --split $S --template 0 --wrist_gate --skip C --out runs/$R/core_${S}_gate.json > logs/core_${R}_${S}_gate.log 2>&1
  done
  echo "$R evaluated (gate) $(date)" >> logs/synth_queue.log
done
echo "SYNTH_FT_DONE $(date)" >> logs/synth_queue.log
