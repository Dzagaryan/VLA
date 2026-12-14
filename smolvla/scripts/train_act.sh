#!/bin/sh
# ACT from scratch (no language, ResNet18 ImageNet backbone) on the wrist-only stage-0 dataset, for comparison with
# SmolVLA. Chunk 50 like SmolVLA. Cores 240-255, frame cache. usage: sh scripts/train_act.sh <run_name> <steps> [args]
set -e
cd /storage/fish_vla
RUN=$1; STEPS=$2; shift 2
export HF_HOME=/storage/fish_vla/.cache/hf
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
TRAIN_EPS=$(venv/bin/python -c "import json;print(json.load(open('lerobot/fish_wrist_v1/splits.json'))['train'])" | tr -d ' ')
exec taskset -c 240-255 venv/bin/python scripts/train_cached.py \
  --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 --policy.optimizer_lr=1e-4 \
  --policy.push_to_hub=false --policy.device=cuda \
  --dataset.repo_id=local/fish_wrist_v1 --dataset.root=/storage/fish_vla/lerobot/fish_wrist_v1 \
  --dataset.episodes="$TRAIN_EPS" --dataset.video_backend=pyav \
  --batch_size=64 --num_workers=4 --steps=$STEPS --save_freq=500 --log_freq=50 \
  --output_dir=/storage/fish_vla/runs/$RUN --job_name=$RUN --wandb.enable=false "$@"
