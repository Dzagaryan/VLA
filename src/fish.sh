#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
raw="/home/a-shangin/vla/esparragos/Manipulator/Dataset/fish_anton_artem"
camera="${CAMERA:-d405}"
data="$PWD/data/fish-$camera-100ms"
run="$PWD/runs/fish-$camera-1epoch"
python="${PYTHON:-$PWD/.venv/bin/python}"
task="pick up the fish from its plate and place it on the plate marked with a cross"
prepare=(--data-root "$raw" --camera "$camera" --val-fraction 0.1 --test-fraction 0.1 --seed 42)

logged() {
    local dir="$PWD/results/${run##*/}"
    mkdir -p "$dir"
    "$python" -u "$@" 2>&1 | tee -a "$dir/$stage.log"
}

stage="${1:-}"
case "$stage" in
    inspect) logged src/prepare.py "${prepare[@]}" --inspect ;;
    prepare) logged src/prepare.py "${prepare[@]}" --instruction "$task" --out "$data"
             wc -l "$PWD/results/${data##*/}"/{train,val,test}.jsonl ;;
    train) logged src/train.py --data "$data" --out "$run" --epochs 1 \
               --batch-size 2 --accumulation 8 --logging-steps 1 ;;
    val|test) logged src/evaluate.py --split "$stage" --data "$data" --run "$run" ;;
    *) echo "Usage: bash src/fish.sh {inspect|prepare|train|val|test}" >&2; exit 2 ;;
esac
