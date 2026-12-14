#!/bin/sh
# SmolVLA fine-tune on the wrist-only fish dataset. Runs inside amir_nas_gpu (sees one GPU: physical GPU 1).
# CPU: pinned to cores 240-255 only (user's rule), small thread budget, frames from the decoded cache.
# usage: sh scripts/train_smolvla.sh <run_name> <steps> [extra lerobot-train args]
set -e
cd /storage/fish_vla
RUN=$1; STEPS=$2; shift 2
export HF_HOME=/storage/fish_vla/.cache/hf
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# dataset and camera mapping (defaults: stage 0, wrist only). Example two-camera run on things_v2:
#   DATASET=things_v2 RENAME='{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
DATASET=${DATASET:-fish_wrist_v1}
RENAME=${RENAME:-'{"observation.images.wrist": "observation.images.camera1"}'}
export DATASET_ROOT=/storage/fish_vla/lerobot/$DATASET
# optional TRAIN_GROUPS="more_fish,more_pig,more_corn": train only on these groups (things_v2)
TRAIN_EPS=$(venv/bin/python -c "
import json, os
sp = json.load(open('$DATASET_ROOT/splits.json')); g = os.environ.get('TRAIN_GROUPS')
print([e for e in sp['train'] if not g or sp['groups'][str(e)] in g.split(',')])" | tr -d ' ')
# markers next to the run dir, read by policy_io.load_policy at eval time
echo "$RENAME" > runs/$RUN.RENAME; echo "$DATASET_ROOT" > runs/$RUN.DATASET
if [ "$REL_ACTIONS" = "1" ]; then touch runs/$RUN.REL_ACTIONS; fi
exec taskset -c 240-255 venv/bin/python scripts/train_cached.py \
  ${POLICY_SRC:---policy.path=lerobot/smolvla_base} \
  --policy.push_to_hub=false --policy.device=cuda \
  --dataset.repo_id=local/$DATASET --dataset.root=$DATASET_ROOT \
  --dataset.episodes="$TRAIN_EPS" --dataset.video_backend=pyav \
  --rename_map="$RENAME" \
  --batch_size=${BATCH:-64} --num_workers=4 --steps=$STEPS --save_freq=500 --log_freq=50 \
  --policy.scheduler_decay_steps=$STEPS --policy.scheduler_warmup_steps=500 \
  --output_dir=/storage/fish_vla/runs/$RUN --job_name=$RUN --wandb.enable=false "$@"
