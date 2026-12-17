source activate.sh
set -C
cd diagnostics
while tmux has-session -t '=vla-control-mask' 2>/dev/null; do sleep 8; done
grep -q MASK_FINISHED masked.log
for model in study-paired-both control-lr5e5 control-mask; do
    for epoch in 1 2 3; do
        python score.py teacher "$model" "$epoch"
    done
done
for model in control-lr5e5 control-mask; do
    for epoch in 1 2 3; do
        python score.py generate "$model" "$epoch"
    done
done
echo "EVALUATED $(date -Is)"
