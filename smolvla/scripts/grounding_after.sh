#!/bin/sh
# word test on the teammates' grounding frames for each SmolVLA team run, as soon as the run is done (best checkpoint by val)
cd /storage/fish_vla
export HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
for EXP in all-objects holdout-fish holdout-pig holdout-corn; do
  until grep -q -E "team_$EXP (done|FAILED)" logs/team.log; do sleep 60; done
  B=$(grep "team_$EXP done" logs/team.log | sed 's/.*best=\([^ ]*\).*/\1/')
  [ -n "$B" ] || continue
  DATASET_ROOT=/storage/fish_vla/lerobot/team_$EXP taskset -c 240-255 venv/bin/python scripts/smol_grounding.py --ckpt $B/pretrained_model \
    --frames $EXP --out runs/team_$EXP/grounding.json > logs/grounding_$EXP.log 2>&1
  echo "grounding $EXP done $(date)" >> logs/team_grounding.log
done
echo GROUNDING_DONE >> logs/team_grounding.log
