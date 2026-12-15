#!/bin/sh
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
taskset -c 240-255 venv/bin/python scripts/scene_video.py --mode camera --flat --eps 53,9 --cams 53:A,9:A --stride 2 --fps 15 --out viz/vid_camera_v8.mp4 > logs/vid_v8.log 2>&1
taskset -c 240-255 venv/bin/python scripts/scene_video.py --mode command --flat --eps 153,126 --cams 153:B,126:B --obj_px 126:fish:330:178 --stride 1 --fps 15 --out viz/vid_command_v8.mp4 >> logs/vid_v8.log 2>&1
echo VIDEOS_V8_DONE >> logs/vid_v8.log
