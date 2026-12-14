#!/bin/sh
# Validation control: evaluates every new checkpoint of a run on the val split while the run trains.
# Writes runs/<run>/checkpoints/<step>/eval_val.json and appends a summary line to runs/<run>/val_log.txt.
# Same CPU pinning as training (cores 240-255). usage: sh scripts/val_watch.sh <run_name>
cd /storage/fish_vla
RUN=$1; R=runs/$RUN
if [ -f runs/$RUN.DATASET ]; then export DATASET_ROOT=$(cat runs/$RUN.DATASET); fi
export HF_HOME=/storage/fish_vla/.cache/hf OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
while true; do
  for c in $(ls -d $R/checkpoints/[0-9]* 2>/dev/null | sort); do
    if [ -f $c/pretrained_model/config.json ] && [ ! -f $c/eval_val.json ]; then
      sleep 20  # let the checkpoint finish writing
      taskset -c 240-255 venv/bin/python scripts/eval_offline.py --ckpt $c/pretrained_model --split val \
        --out $c/eval_val.json > $c/eval_val.log 2>&1
      venv/bin/python -c "import json,sys;r=json.load(open('$c/eval_val.json'));p=r['policy'];h=r['hold_baseline'];print('$(basename $c)', 'val_loss=%.4f'%r['val_loss'], 'joints@1=%.2f joints@10=%.2f joints@50=%.2f grip@10=%.2f | hold joints@10=%.2f'%(p['joints_deg@1'],p['joints_deg@10'],p['joints_deg@50'],p['gripper_mm@10'],h['joints_deg@10']))" >> $R/val_log.txt 2>&1 || echo "$(basename $c) eval failed, see $c/eval_val.log" >> $R/val_log.txt
    fi
  done
  if grep -q "End of training" logs/$RUN.log 2>/dev/null; then
    n_ck=$(ls -d $R/checkpoints/[0-9]* | wc -l); n_ev=$(ls $R/checkpoints/[0-9]*/eval_val.json 2>/dev/null | wc -l)
    [ "$n_ck" = "$n_ev" ] && break
  fi
  sleep 30
done
echo done >> $R/val_log.txt
