source activate.sh
set -C
test ! -e runs/control-lr5e5 && test ! -e results/control-lr5e5 || exit 1
python -u src/train.py --data "$PWD/results/study-splits-paired-both" --out "$PWD/runs/control-lr5e5" --epochs 3 --batch-size 8 --accumulation 2 --logging-steps 1 --test-curve --lr 0.00005
echo "TRAIN_FINISHED $(date -Is)"
