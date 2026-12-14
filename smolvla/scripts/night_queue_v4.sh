#!/bin/sh
# Night queue v4 (after Fable review 6). Replaces the tail of v3 while core_2cam_bal trains:
#   1. wait for core_2cam_bal, evaluate it like the core runs (full);
#   2. controls for core_wrist, core_2cam, core_2cam_bal: rewording with a trained wording (template 1, A only,
#      saves whole plan paths for the top view figure); for two-camera runs B and C again with the same-episode
#      external-frame control;
#   3. core_wrist_b40: wrist only with batch 40 x 8000 steps, the same schedule as core_2cam (removes the
#      steps/batch confound of the camera comparison); replaces core_wrist_bal;
#   4. core_2cam_more only if core_2cam_bal shifts plans towards the named object (val, CI above 0).
# usage: sh scripts/night_queue_v4.sh
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
EV="taskset -c 240-255 venv/bin/python scripts/eval_core.py"
evalrun() {  # evalrun <run> [full]
  R=$1; C=runs/$R/checkpoints/last/pretrained_model
  $EV --ckpt $C --split val --template 0 --out runs/$R/core_val_t0.json > logs/core_${R}_val_t0.log 2>&1
  $EV --ckpt $C --split train --template 0 --skip B --out runs/$R/core_train_A.json > logs/core_${R}_train_A.log 2>&1
  if [ "$2" = "full" ]; then
    $EV --ckpt $C --split val --template 3 --skip B --out runs/$R/core_val_t3.json > logs/core_${R}_val_t3.log 2>&1
    $EV --ckpt $C --split shifted --template 0 --skip A --out runs/$R/core_shifted.json > logs/core_${R}_shifted.log 2>&1
    $EV --ckpt runs/$R/checkpoints/001000/pretrained_model --split val --template 0 --skip B --out runs/$R/core_val_t0_step1000.json > logs/core_${R}_val_step1000.log 2>&1
  fi
  echo "$R evaluated $(date)" >> logs/night.log
}
controls() {  # controls <run> [2cam]
  R=$1; C=runs/$R/checkpoints/last/pretrained_model
  $EV --ckpt $C --split val --template 0 --reword 1 --skip B --out runs/$R/core_val_t0_rw1.json > logs/core_${R}_val_rw1.log 2>&1
  $EV --ckpt $C --split val --template 0 --skip A --out runs/$R/core_val_BC.json > logs/core_${R}_val_BC.log 2>&1
  echo "$R controls done $(date)" >> logs/night.log
}
W2='{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
W1='{"observation.images.wrist": "observation.images.camera1"}'
LORA_T='--peft.target_modules=model\.vlm_with_expert\.vlm\..*\.(q|k|v|o)_proj'
LORA_F='--peft.full_training_modules=[lm_expert,state_proj,action_in_proj,action_out_proj,action_time_mlp_in,action_time_mlp_out]'
run() {  # run <name> <rename json> <train groups, comma list or ""> <batch> <steps> [plain = no reweighting]
  NAME=$1; REN=$2; GR=$3; BS=$4; ST=$5; if [ "$6" = "plain" ]; then BAL=0; else BAL=1; fi
  (sleep 60; sh scripts/val_watch.sh $NAME > logs/val_watch_$NAME.log 2>&1) &
  W=$!
  BATCH=$BS TRAIN_GROUPS="$GR" DATASET=things_v2 RENAME="$REN" REL_ACTIONS=1 AUG=light BALANCE=$BAL LAYOUT_W=$BAL \
    sh scripts/train_smolvla.sh $NAME $ST --peft.method_type=LORA --peft.r=16 "$LORA_T" "$LORA_F" > logs/$NAME.log 2>&1
  if ! grep -q "End of training" logs/$NAME.log; then
    pkill -f "val_watch.sh $NAME\$" ; kill $W 2>/dev/null; echo "$NAME FAILED $(date)" >> logs/night.log; return 1
  fi
  wait $W
  chown -R 4200401:4200401 runs logs
}
# 1. core_2cam_bal is trained by the v3 queue (killed; its training process goes on)
while pgrep -f "train_cached.py" > /dev/null || pgrep -f "val_watch.sh core_2cam_bal" > /dev/null; do sleep 60; done
if grep -q "End of training" logs/core_2cam_bal.log; then
  evalrun core_2cam_bal full
else
  echo "core_2cam_bal FAILED $(date)" >> logs/night.log
fi
# 2. controls
controls core_wrist; controls core_2cam 2cam
[ -f runs/core_2cam_bal/checkpoints/last/pretrained_model/config.json ] && controls core_2cam_bal 2cam
chown -R 4200401:4200401 runs logs
# 3. the wrist-only run on the two-camera schedule
run core_wrist_b40 "$W1" "" 40 8000 plain && { evalrun core_wrist_b40 full; controls core_wrist_b40; }
chown -R 4200401:4200401 runs logs
# 4. 3-object scenes only, if reweighting helped the command
if venv/bin/python -c "import json,sys; d=json.load(open('runs/core_2cam_bal/core_val_t0.json'))['A_decision']; sys.exit(0 if d['toward_named_ci'][0] > 0 else 1)" 2>/dev/null; then
  run core_2cam_more "$W2" more_fish,more_pig,more_corn 40 8000 && { evalrun core_2cam_more; controls core_2cam_more 2cam; }
else
  echo "core_2cam_more skipped: core_2cam_bal does not shift plans towards the named object $(date)" >> logs/night.log
fi
chown -R 4200401:4200401 runs logs
echo "night queue v4 done $(date)" >> logs/night.log
