#!/bin/sh
# SmolVLA on the teammates' splits (make_team_splits.py), our recipe: LoRA r16 on VLM attention + full action
# expert, relative actions, light aug, batch 40, seed 42, about 9 epochs; checkpoint picked by our val rule
# (lowest val joints_deg@50, eval_offline.py via val_watch.sh); the last checkpoint is scored too.
# Scoring: eval_compare.py (team metric at 100 ms + horizon curve, baselines, sign accuracy, cost).
# usage: sh scripts/team_queue.sh exp1 exp2 ...
cd /storage/fish_vla
export HF_HOME=/storage/fish_vla/.cache/hf TOKENIZERS_PARALLELISM=false TORCH_THREADS=2
L=logs/team${SUFFIX:-}.log
W1='{"observation.images.wrist": "observation.images.camera1"}'
W2='{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
LORA_T='--peft.target_modules=model\.vlm_with_expert\.vlm\..*\.(q|k|v|o)_proj'
LORA_F='--peft.full_training_modules=[lm_expert,state_proj,action_in_proj,action_out_proj,action_time_mlp_in,action_time_mlp_out]'
for EXP in "$@"; do
  RUN=team_$EXP${SUFFIX:-}; ROOT=/storage/fish_vla/lerobot/team_$EXP
  CAMS=$(venv/bin/python -c "import json;print(json.load(open('$ROOT/splits.json'))['cameras'])")
  if [ "$CAMS" = "both" ]; then REN="$W2"; else REN="$W1"; fi
  STEPS=$(venv/bin/python -c "
import json, os
sp = json.load(open('$ROOT/splits.json')); tr = set(sp['train'])
if sp['source'] == 'fish_wrist_v1':
    fr = [e['frames'] for i, e in enumerate(json.load(open('$ROOT/fish_build_report.json'))['episodes']) if i in tr]
else:
    fr = [r['frames'] for r in json.load(open('$ROOT/build_report.json')) if r['episode'] in tr]
print(max(1000, int(round(9 * sum(fr) / 40 / 500)) * 500))")
  echo "$RUN cams=$CAMS steps=$STEPS start $(date)" >> $L
  (sleep 60; sh scripts/val_watch.sh $RUN > logs/val_watch_$RUN.log 2>&1) &
  W=$!
  BATCH=40 DATASET=team_$EXP RENAME="$REN" REL_ACTIONS=1 AUG=light BALANCE=0 LAYOUT_W=0 \
    sh scripts/train_smolvla.sh $RUN $STEPS --seed=${SEED:-42} --peft.method_type=LORA --peft.r=16 "$LORA_T" "$LORA_F" > logs/$RUN.log 2>&1
  if ! grep -q "End of training" logs/$RUN.log; then kill $W 2>/dev/null; echo "$RUN FAILED $(date)" >> $L; continue; fi
  wait $W
  B=$(venv/bin/python -c "
import glob, json, os
ev = glob.glob('runs/$RUN/checkpoints/[0-9]*/eval_val.json')
print(os.path.dirname(min(ev, key=lambda f: json.load(open(f))['policy']['joints_deg@50'])))")
  PARTS=$(venv/bin/python -c "import json;sp=json.load(open('$ROOT/splits.json'));print(' '.join(k for k in sp if k not in ('train','templates','groups','cameras','source','missing_sessions')))")
  for P in $PARTS; do
    for C in best last; do
      if [ $C = best ]; then CK=$B; else CK=runs/$RUN/checkpoints/last; fi
      DATASET_ROOT=$ROOT taskset -c 240-255 venv/bin/python scripts/eval_compare.py --ckpt $CK/pretrained_model --split $P --stride 1 \
        --out runs/$RUN/compare_${P}_$C.json > logs/compare_${RUN}_${P}_$C.log 2>&1
    done
  done
  echo "$RUN done best=$B $(date)" >> $L
  chown -R 4200401:4200401 runs/$RUN logs 2>/dev/null
done
echo TEAM_QUEUE${SUFFIX:-}_DONE >> $L
