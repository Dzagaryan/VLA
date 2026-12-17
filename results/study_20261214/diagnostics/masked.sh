source activate.sh
set -C
while tmux has-session -t '=vla-control-lr' 2>/dev/null; do sleep 8; done
grep -q TRAIN_FINISHED diagnostics/train.log
test ! -e runs/control-mask && test ! -e results/control-mask || exit 1
python -u diagnostics/train_masked.py --data "$PWD/results/study-splits-paired-both" --out "$PWD/runs/control-mask" --epochs 3 --batch-size 8 --accumulation 2 --logging-steps 1 --test-curve --lr 0.0002
echo "MASK_FINISHED $(date -Is)"
