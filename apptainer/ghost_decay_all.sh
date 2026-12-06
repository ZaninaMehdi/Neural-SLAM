#!/bin/bash
# Submit every ghost-decay configuration as its own Slurm job.
#   bash apptainer/ghost_decay_all.sh [episodes=3] [time=01:00:00]
# 3 episodes  = 14 x 3  = 42 episodes per config  (~10 min each on an H100)
# 71 episodes = 14 x 71 = 994 episodes per config (~2 h each: use time 03:00:00)
set -e
EPS=${1:-3}; TIME=${2:-01:00:00}
cd "$(dirname "$0")/.."
for CFG in original lam099 lam095 lam090 lo_L2 lo_L2_w03 oracle_fov oracle_full \
           colttl30 rot combo final; do
    sbatch --time=$TIME --job-name=ghost-$CFG apptainer/ghost_decay.sh $CFG $EPS
done
