#!/bin/sh
# After the SmolVLA queue: for each run take the best checkpoint by val plan error, evaluate it once on the
# test split and run the pseudo closed-loop analysis on val. Writes runs/summary_smolvla.txt.
cd /storage/fish_vla
until [ -f logs/queue_done.txt ]; do sleep 60; done
export HF_HOME=/storage/fish_vla/.cache/hf OMP_NUM_THREADS=2 TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
for RUN in smolvla_v3 smolvla_v4_reg smolvla_norobotpt smolvla_lora_vlm smolvla_lora_expert; do
  ls runs/$RUN/checkpoints/[0-9]*/eval_val.json > /dev/null 2>&1 || continue
  BEST=$(venv/bin/python -c "
import json,glob,os
print(os.path.dirname(min(glob.glob('runs/$RUN/checkpoints/[0-9]*/eval_val.json'), key=lambda f: json.load(open(f))['policy']['joints_deg@50'])))")
  [ -f $BEST/eval_test.json ] || taskset -c 240-255 venv/bin/python scripts/eval_offline.py --ckpt $BEST/pretrained_model \
      --split test --out $BEST/eval_test.json > $BEST/eval_test.log 2>&1
  [ -f $BEST/analysis_replan_val.json ] || taskset -c 240-255 venv/bin/python scripts/analyze.py --ckpt $BEST/pretrained_model \
      --mode replan --modes teacher,10,ens > runs/$RUN/analysis_replan_best.log 2>&1
done
venv/bin/python - <<'EOF' > runs/summary_smolvla.txt
import json, glob, os
rows = []
for run in ["smolvla_v3", "smolvla_v4_reg", "smolvla_norobotpt", "smolvla_lora_vlm", "smolvla_lora_expert"]:
    ev = glob.glob(f"runs/{run}/checkpoints/[0-9]*/eval_val.json")
    if not ev: continue
    b = min(ev, key=lambda f: json.load(open(f))["policy"]["joints_deg@50"]); d = os.path.dirname(b)
    v = json.load(open(b))["policy"]; t = json.load(open(f"{d}/eval_test.json"))
    rows.append((run, os.path.basename(d), v["joints_deg@10"], v["joints_deg@50"], t["policy"]["joints_deg@10"],
                 t["policy"]["joints_deg@50"], t["policy"]["gripper_mm@10"], t["hold_baseline"]["joints_deg@50"]))
print("run | best step | val joints@10 | val joints@50 | test joints@10 | test joints@50 | test gripper@10 | test hold joints@50")
for r in rows: print(" | ".join([r[0], r[1]] + [f"{x:.2f}" for x in r[2:]]))
EOF
echo done >> runs/summary_smolvla.txt
