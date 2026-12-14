#!/bin/sh
# Night queue v3 (one GPU; after Fable review 5). Starts with core_2cam: two cameras do not fit batch 64 in 44 GB,
# so two-camera runs use batch 40 x 8000 steps (the same ~320k samples as batch 64 x 5000; batch 48 used 42 of
# 44 GB, leaving no room for the validation eval that runs next to training).
# All comparisons at the final checkpoint ("last"), not the per-run "best" one.
#   1. core_wrist, core_2cam: val (training wording, all parts), val held-out wording (A), shifted camera (B, C),
#      A at step 1000, counterfactual commands on train scenes (A).
#   2. runs with reweighted sampling by layout ambiguity (BALANCE=1 LAYOUT_W=1): core_2cam_bal, core_2cam_more
#      (3-object scenes only), core_wrist_bal; each evaluated like 1 (val + train A).
# usage: sh scripts/night_queue.sh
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
  if ! grep -q "End of training" logs/$NAME.log; then  # crashed: stop its watcher, skip its eval, go on
    pkill -f "val_watch.sh $NAME\$" ; kill $W 2>/dev/null; echo "$NAME FAILED $(date)" >> logs/night.log; return
  fi
  wait $W
  [ "$6" = "plain" ] || evalrun $NAME
  chown -R 4200401:4200401 runs logs
}
run core_2cam "$W2" "" 40 8000 plain
evalrun core_wrist full; evalrun core_2cam full
chown -R 4200401:4200401 runs logs
run core_2cam_bal "$W2" "" 40 8000
run core_2cam_more "$W2" more_fish,more_pig,more_corn 40 8000
run core_wrist_bal "$W1" "" 64 5000
echo "night queue done $(date)" >> logs/night.log
