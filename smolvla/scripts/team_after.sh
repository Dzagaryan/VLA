#!/bin/sh
# after the main team queue: second seed (1234, as the teammates' TurboVLA repeats) on paired-both and common
cd /storage/fish_vla
until grep -q TEAM_QUEUE_DONE logs/team.log; do sleep 60; done
SEED=1234 SUFFIX=_s1234 sh scripts/team_queue_seed.sh paired-both common
