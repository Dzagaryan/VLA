#!/bin/sh
# Night queue v6 (after Fable review 8): replaces the tail of v5 while core_2cam_s2 trains.
# Old v5 header: Starts when v4 is done:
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
TRAIN_PID=$1; WATCH_PID=$2  # the core_2cam_s2 train_cached and val_watch processes started by v5
alive() {  # a zombie counts as finished: PID 1 in this container (sleep infinity) does not reap orphans
  S=$(ps -o stat= -p $1 2>/dev/null); [ -n "$S" ] && [ "${S#Z}" = "$S" ]
}
while alive $TRAIN_PID; do sleep 60; done
while alive $WATCH_PID; do sleep 30; done
chown -R 4200401:4200401 runs logs
if grep -q "End of training" logs/core_2cam_s2.log; then evalrun core_2cam_s2 full; controls core_2cam_s2; else echo "core_2cam_s2 FAILED $(date)" >> logs/night.log; fi
# test split, once, decisions frozen (Fable review 8): A, B and C at the trained wording 0
for R in core_wrist_b40 core_2cam core_2cam_bal core_2cam_s2; do
  [ -d runs/$R/checkpoints/last ] && $EV --ckpt runs/$R/checkpoints/last/pretrained_model --split test --template 0 \
    --out runs/$R/core_test_t0.json > logs/core_${R}_test_t0.log 2>&1
done
echo "test split evaluated $(date)" >> logs/night.log
chown -R 4200401:4200401 runs logs
run core_wrist_b40_s2 "$W1" "" 40 8000 plain --seed=2 && { evalrun core_wrist_b40_s2 full; controls core_wrist_b40_s2; }
chown -R 4200401:4200401 runs logs
echo "night queue v6 done $(date)" >> logs/night.log
