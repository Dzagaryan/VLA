#!/bin/sh
# Core experiment on things_v2, one run after another on GPU 1, each with its validation watcher.
#   core_wrist: wrist camera only            (wrist -> camera1; the external camera is not given to the policy)
#   core_2cam : wrist + external D435 camera (wrist -> camera1, ext -> camera2)
# Both: relative actions, LoRA r16 on the VLM attention + full action expert, light image augmentation, 5000 steps.
# Waits for build_v2.py to finish, then builds the decoded-frame cache. usage: sh scripts/run_core_v2.sh
cd /storage/fish_vla
until grep -q "'shifted'" logs/build_v2.log 2>/dev/null; do
  if ! pgrep -f "scripts/build_v2.py" > /dev/null; then echo "build_v2 is not running and not finished"; exit 1; fi
  sleep 30
done
taskset -c 240-255 venv/bin/python scripts/frame_cache.py lerobot/things_v2 > logs/frame_cache_v2.log 2>&1 || exit 1
chown -R 4200401:4200401 lerobot/things_v2

LORA="--peft.method_type=LORA --peft.r=16"
run() {  # run <name> <rename json>
  NAME=$1; REN=$2
  (sleep 60; sh scripts/val_watch.sh $NAME > logs/val_watch_$NAME.log 2>&1) &
  W=$!
  DATASET=things_v2 RENAME="$REN" REL_ACTIONS=1 AUG=light sh scripts/train_smolvla.sh $NAME 5000 $LORA \
    '--peft.target_modules=model\.vlm_with_expert\.vlm\..*\.(q|k|v|o)_proj' \
    '--peft.full_training_modules=[lm_expert,state_proj,action_in_proj,action_out_proj,action_time_mlp_in,action_time_mlp_out]' \
    > logs/$NAME.log 2>&1
  wait $W
  chown -R 4200401:4200401 runs logs
}
run core_wrist '{"observation.images.wrist": "observation.images.camera1"}'
run core_2cam '{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
echo "core queue done"
