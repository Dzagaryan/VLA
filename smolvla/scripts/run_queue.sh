#!/bin/sh
# SmolVLA training variants, one after another on GPU 1, each with its validation watcher.
# Starts after smolvla_v4_reg is finished. usage: sh scripts/run_queue.sh
cd /storage/fish_vla
until grep -q "End of training" logs/smolvla_v4_reg.log 2>/dev/null && grep -q "^done" runs/smolvla_v4_reg/val_log.txt 2>/dev/null; do sleep 30; done
run() {  # run <name> <policy source args, or - for the default smolvla_base> <extra args...>
  NAME=$1; SRC=$2; shift 2
  (sleep 60; sh scripts/val_watch.sh $NAME > logs/val_watch_$NAME.log 2>&1) &
  W=$!
  ( if [ "$SRC" != "-" ]; then export POLICY_SRC="$SRC"; fi; sh scripts/train_smolvla.sh $NAME 5000 "$@" > logs/$NAME.log 2>&1 )
  wait $W
  chown -R 4200401:4200401 runs logs
}
run smolvla_full - --policy.train_expert_only=false --policy.freeze_vision_encoder=false
run smolvla_norobotpt "--policy.type=smolvla --policy.load_vlm_weights=true"
run smolvla_lora_vlm - --peft.method_type=LORA --peft.r=16 '--peft.target_modules=model\.vlm_with_expert\.vlm\..*\.(q|k|v|o)_proj' '--peft.full_training_modules=[lm_expert,state_proj,action_in_proj,action_out_proj,action_time_mlp_in,action_time_mlp_out]'
run smolvla_lora_expert - --peft.method_type=LORA --peft.r=16
echo queue done > logs/queue_done.txt
