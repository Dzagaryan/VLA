#!/bin/sh
# Wait until run $1 has finished training and its validation watcher is done, then run the given command.
# usage: sh scripts/queue_after.sh <run_to_wait_for> <command...>
cd /storage/fish_vla
PREV=$1; shift
until grep -q "End of training" logs/$PREV.log 2>/dev/null && grep -q "^done" runs/$PREV/val_log.txt 2>/dev/null; do sleep 30; done
exec "$@"
