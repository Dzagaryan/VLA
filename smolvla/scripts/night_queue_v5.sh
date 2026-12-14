#!/bin/sh
# Night queue v5 (after Fable review 7). Starts when v4 is done:
#   1. C with the donor's first frame (donor arm away from its plate) for core_2cam and core_2cam_bal;
#   2. second seed of core_2cam (the camera claim rests on one seed), full eval + controls;
#   3. second seed of core_wrist_b40, full eval + controls.
# The test split is not evaluated here: once, after the decisions are frozen.
# usage: sh scripts/night_queue_v5.sh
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
run() {  # run <name> <rename json> <train groups, comma list or ""> <batch> <steps> [plain = no reweighting] [extra arg]
  NAME=$1; REN=$2; GR=$3; BS=$4; ST=$5; if [ "$6" = "plain" ]; then BAL=0; else BAL=1; fi
  (sleep 60; sh scripts/val_watch.sh $NAME > logs/val_watch_$NAME.log 2>&1) &
  W=$!
  BATCH=$BS TRAIN_GROUPS="$GR" DATASET=things_v2 RENAME="$REN" REL_ACTIONS=1 AUG=light BALANCE=$BAL LAYOUT_W=$BAL \
    sh scripts/train_smolvla.sh $NAME $ST --peft.method_type=LORA --peft.r=16 "$LORA_T" "$LORA_F" $7 > logs/$NAME.log 2>&1
  if ! grep -q "End of training" logs/$NAME.log; then
    pkill -f "val_watch.sh $NAME\$" ; kill $W 2>/dev/null; echo "$NAME FAILED $(date)" >> logs/night.log; return 1
  fi
  wait $W
  chown -R 4200401:4200401 runs logs
}
while ! grep -q "night queue v4 done" logs/night.log; do sleep 60; done
for R in core_2cam core_2cam_bal; do
  $EV --ckpt runs/$R/checkpoints/last/pretrained_model --split val --template 0 --skip A --donor_phase start \
    --out runs/$R/core_val_C_start.json > logs/core_${R}_val_C_start.log 2>&1
done
echo "C with early donor frames done $(date)" >> logs/night.log
chown -R 4200401:4200401 runs logs
run core_2cam_s2 "$W2" "" 40 8000 plain --seed=2 && { evalrun core_2cam_s2 full; controls core_2cam_s2; }
chown -R 4200401:4200401 runs logs
run core_wrist_b40_s2 "$W1" "" 40 8000 plain --seed=2 && { evalrun core_wrist_b40_s2 full; controls core_wrist_b40_s2; }
chown -R 4200401:4200401 runs logs
echo "night queue v5 done $(date)" >> logs/night.log
