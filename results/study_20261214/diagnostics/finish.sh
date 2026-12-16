source activate.sh
set -C
cd diagnostics
while tmux has-session -t '=vla-diag-queue' 2>/dev/null; do sleep 8; done
grep -q EVALUATED queue.log
python effects.py tokens actions
python summarize.py
python verify.py
