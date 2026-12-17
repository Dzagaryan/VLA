#!/usr/bin/env bash
# Run from WSL. Keep each submitted version of the scripts beside the server's src/.
set -euo pipefail
cd "$(dirname "$0")"
host="${VLA_HOST:-nabo}"
gpu="${1:-0}"
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Usage: bash src/launch_study.sh [GPU index]" >&2; exit 2; }
remote=/home/a-shangin/vla/OpenVla
connect=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host")

folder=$("${connect[@]}" bash -s -- "$remote" "$gpu" <<'REMOTE'
set -euo pipefail
cd "$1"
command -v tmux >/dev/null
if tmux has-session -t '=vla-study' 2>/dev/null; then
    echo "vla-study is already running" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$2"
.venv/bin/python - <<'PY' >&2
import cv2, torch, peft, transformers, matplotlib, zstandard
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Select a GPU with bf16 support")
print(torch.cuda.get_device_name(), "free GiB", round(torch.cuda.mem_get_info()[0] / 2**30, 1))
PY
mkdir -p results/study
mktemp -d study-src.XXXXXXXX
REMOTE
)
[[ "$folder" =~ ^study-src\.[a-zA-Z0-9]+$ ]] || { echo "Unexpected remote path: $folder" >&2; exit 1; }
tar -cf - study.py prepare.py train.py evaluate.py observation.py result_paths.py training_report.py requirements.txt |
    "${connect[@]}" "cd $remote && tar -xf - -C $folder"
"${connect[@]}" bash -s -- "$remote" "$folder" "$gpu" <<'REMOTE'
set -euo pipefail
cd "$1"
.venv/bin/python "$2/study.py" --help >/dev/null
log=results/study/series.log
printf '\n%s  %s  GPU %s\n' "$(date -Is)" "$2" "$3" >> "$log"
tmux new-session -d -s vla-study -c "$PWD" \
    "CUDA_VISIBLE_DEVICES=$3 .venv/bin/python -u $2/study.py all >> $log 2>&1"
echo "Submitted $PWD/$2 in tmux vla-study. Log: $PWD/$log"
REMOTE
