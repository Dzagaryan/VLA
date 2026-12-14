#!/bin/sh
# Synthetic re-layout v2 (after Fable review): distractors at grasp spots of the same group, a fill patch under every
# pasted item plus a decoy, target scale limited, frames up to the motion onset + 10, frames cut by the edge dropped.
# 1) build relayout2_ext and check the leak; 2) wait for the v1 fine-tune queue; 3) fine-tune core_2cam_bal 2500 steps
# on the synthetic mix (synth2) and on the same frames with real images (ctrl2); 4) real-frame command test with the
# wrist gate; 5) command test on held-out synthetic frames for synth2, ctrl2, core_2cam_bal and the v1 model.
cd /storage/fish_vla
export DATASET_ROOT=/storage/fish_vla/lerobot/things_v2 HF_HOME=/storage/fish_vla/.cache/hf TORCH_THREADS=2 TOKENIZERS_PARALLELISM=false
EV="taskset -c 240-255 venv/bin/python scripts/eval_core.py"
SE="taskset -c 240-255 venv/bin/python scripts/synth_eval.py"
S2=/storage/fish_vla/synth/relayout2_ext
W2='{"observation.images.wrist": "observation.images.camera1", "observation.images.ext": "observation.images.camera2"}'
L=logs/synth_queue.log
echo "v2 train start $(date) (data built beforehand)" >> $L
ft() {  # ft <name> <SYNTH_REAL>
  POLICY_SRC="--policy.path=/storage/fish_vla/runs/core_2cam_bal/checkpoints/last/pretrained_model" PEFT_TRAINABLE=1 \
  BATCH=40 DATASET=things_v2 RENAME="$W2" REL_ACTIONS=1 AUG=light BALANCE=1 LAYOUT_W=1 WRIST_GATE=1 \
  SYNTH=$S2 SYNTH_REAL=$2 sh scripts/train_smolvla.sh $1 2500 > logs/$1.log 2>&1
  grep -q "End of training" logs/$1.log && echo "$1 trained $(date)" >> $L || echo "$1 FAILED $(date)" >> $L
  # LeRobot saves only the adapter when training a loaded PEFT policy: add the policy config next to it
  for c in runs/$1/checkpoints/*/pretrained_model; do [ -f $c/config.json ] || cp runs/core_2cam_bal/checkpoints/last/pretrained_model/config.json $c/; done
}
rm -rf runs/core_2cam_bal_synth2 runs/core_2cam_bal_ctrl2
ft core_2cam_bal_synth2 0
ft core_2cam_bal_ctrl2 1
for R in core_2cam_bal_synth2 core_2cam_bal_ctrl2; do
  C=runs/$R/checkpoints/last/pretrained_model
  for S in val test; do
    $EV --ckpt $C --split $S --template 0 --wrist_gate --skip C --out runs/$R/core_${S}_gate.json > logs/core_${R}_${S}_gate.log 2>&1
  done
  echo "$R evaluated (gate) $(date)" >> $L
done
for R in core_2cam_bal_synth2 core_2cam_bal_ctrl2 core_2cam_bal core_2cam_bal_synth; do
  $SE --synth $S2 --ckpt runs/$R/checkpoints/last/pretrained_model --out runs/$R/synth2_cmd.json > logs/synth2_cmd_$R.log 2>&1
  echo "$R synth-test $(tail -1 logs/synth2_cmd_$R.log | cut -c1-160)" >> $L
done
echo "SYNTH_V2_DONE $(date)" >> $L
