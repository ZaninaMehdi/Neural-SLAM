#!/bin/bash
#SBATCH --account=rrg-lajoiepy
#SBATCH --job-name=slam-ft
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
# Fine-tune the Neural SLAM module (mapper + pose estimator) with rendered
# moving red boxes in view. Global and local policies stay frozen and only
# drive the agent. Labels are the usual depth-based ones (fp_proj,
# fp_explored, pose_err): a rendered box is in depth, so its cells are
# labelled obstacle in every frame where it is visible.
#
#   sbatch apptainer/finetune_slam.sh [exp_name=slam_ft_box3] [extra main.py args...]
#
# Data: Gibson TRAIN split (72 scenes; val is kept for evaluation), random box
# routes, 3 boxes per episode (boxes are in view in only a minority of frames,
# so most frames stay static scenes). The agent runs with the `final` fixes
# (log-odds map, collision TTL 30, heading kept on contact), as at test time.
# Checkpoints: dump/<exp>/periodic_<frames>.slam every 140k frames
# (10k steps per process), plus models/<exp>/model_best.slam (lowest
# running training loss).
set -eo pipefail
EXP=${1:-slam_ft_box3}; shift $(( $# < 1 ? $# : 1 ))
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "== $EXP: fine-tune SLAM with rendered boxes, extra flags: $*"
apptainer/ans.sh python main.py --split train --eval 0 --auto_gpu_config 0 -n 14 \
    --num_episodes 1000000 --max_episode_length 1000 \
    --train_global 0 --train_local 0 --train_slam 1 \
    --load_global pretrained_models/model_best.global \
    --load_local pretrained_models/model_best.local \
    --load_slam pretrained_models/model_best.slam \
    --slam_optimizer adam,lr=0.00003 --slam_memory_size 50000 \
    --slam_iterations 5 --slam_batch_size 72 \
    --save_periodic 140000 --print_images 0 --log_interval 10 \
    --dump_location $HOME/scratch/ans_runs --exp_name $EXP --seed 7 \
    --dyn_mode random --num_dyn_obj 3 --dyn_block 1 -withRendering \
    --dyn_log_traj 0 \
    --map_update logodds --lo_clamp 2 --lo_free_w 0.3 \
    --dyn_col_ttl 30 --dyn_block_rot 1 \
    "$@"
