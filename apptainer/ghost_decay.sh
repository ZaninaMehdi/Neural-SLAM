#!/bin/bash
#SBATCH --account=rrg-lajoiepy
#SBATCH --job-name=ghost
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Ghost-decay experiments (docs/GHOST_DECAY_EXPERIMENTS.md): one configuration,
# pretrained models, no training, one rendered moving box.
#
#   sbatch apptainer/ghost_decay.sh <config> [episodes=3] [split=val_mt] [extra main.py args...]
#
# Example: sbatch apptainer/ghost_decay.sh final 3
# Output:  $HOME/scratch/ans_runs/dump/<config>_ep<episodes>[_<split>]/
# Can also run inside an salloc session: bash apptainer/ghost_decay.sh final 3
# Phantom boxes (drawn into the map, not rendered): add
#   --export=ALL,DYN_VIEW=-matrixManipulation   to sbatch (default: -withRendering)
set -eo pipefail
CFG=${1:?config name, see list below}; EPS=${2:-3}; SPLIT=${3:-val_mt}
shift $(( $# < 3 ? $# : 3 ))
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

# ---- one line per configuration: the flags added to the common command ----
case $CFG in
  original)    F="" ;;                                                      # Step 2/6: original max update
  lam099)      F="--map_decay 0.99" ;;                                      # Step 3: lambda decay
  lam098)      F="--map_decay 0.98" ;;
  lam095)      F="--map_decay 0.95" ;;
  lam090)      F="--map_decay 0.90" ;;
  lo_L4)       F="--map_update logodds --lo_clamp 4" ;;                     # Step 4: log-odds
  lo_L2)       F="--map_update logodds --lo_clamp 2" ;;
  lo_L2_w03)   F="--map_update logodds --lo_clamp 2 --lo_free_w 0.3" ;;     # Step 5/6: ghost fix (A)
  oracle_fov)  F="-matrixManipulation --dyn_fov_only 1" ;;                  # Step 7: true box in map, in view only
  oracle_full) F="-matrixManipulation --dyn_fov_only 0" ;;                  #         true box in map, everywhere
  colttl30)    F="--dyn_col_ttl 30" ;;                                      # Step 9: collision fix (B)
  rot)         F="--dyn_block_rot 1" ;;                                     # Step 10: rotation fix (C) alone
  combo)       F="--map_update logodds --lo_clamp 2 --lo_free_w 0.3 --dyn_col_ttl 30" ;;   # A + B
  final)       F="--map_update logodds --lo_clamp 2 --lo_free_w 0.3 --dyn_col_ttl 30 --dyn_block_rot 1" ;;  # A + B + C
  *) echo "unknown config '$CFG'"; sed -n '/^case/,/^esac/p' "$0"; exit 1 ;;
esac

case $SPLIT in
  val_mt) N=14; TAG="" ;;                 # all 14 scenes, one process per scene
  *) N=$(ls data/datasets/pointnav/gibson/v1/$SPLIT/content | wc -l); TAG="_$SPLIT" ;;
esac
EXP=${CFG}_ep${EPS}${TAG}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "== $EXP: $N scenes x $EPS episodes, flags: $F $*"
apptainer/ans.sh python main.py --split $SPLIT --eval 1 --auto_gpu_config 0 -n $N \
    --num_episodes $EPS --max_episode_length 1000 \
    --train_global 0 --train_local 0 --train_slam 0 \
    --load_global pretrained_models/model_best.global \
    --load_local pretrained_models/model_best.local \
    --load_slam pretrained_models/model_best.slam \
    --print_images 0 --log_interval 100 \
    --dump_location $HOME/scratch/ans_runs --exp_name $EXP \
    --dyn_mode known --dyn_block 1 ${DYN_VIEW:--withRendering} --num_dyn_obj 1 \
    $F "$@"
