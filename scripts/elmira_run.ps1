# One Elmira run with the same settings as scripts/elmira_lambda_sweep.ps1
# (val_mt_elmira, 2 episodes, 1000 steps, frames saved), plus extra flags.
# Usage (from the Neural-SLAM folder):
#   powershell -File scripts/elmira_run.ps1 <exp_name> [extra main.py args...]
# Example: powershell -File scripts/elmira_run.ps1 elmira_lo_L4 --map_update logodds --lo_clamp 4
param([Parameter(Mandatory=$true)][string]$Exp,
      [Parameter(ValueFromRemainingArguments=$true)][string[]]$Extra)
$repo = Split-Path -Parent $PSScriptRoot
$cmd = "python main.py --split val_mt_elmira --eval 1 --auto_gpu_config 0 -n 1 " +
       "--num_episodes 2 --max_episode_length 1000 " +
       "--train_global 0 --train_local 0 --train_slam 0 " +
       "--load_global pretrained_models/model_best.global " +
       "--load_local pretrained_models/model_best.local " +
       "--load_slam pretrained_models/model_best.slam " +
       "--print_images 1 --log_interval 100 " +
       "--dump_location ./runs --exp_name $Exp " +
       "--dyn_mode known --dyn_block 1 -withRendering --num_dyn_obj 1 " +
       "--dyn_traj_dir ./runs/dyn_traj " + ($Extra -join ' ')
Write-Host "=== $Exp ==="
docker run --rm --gpus all --shm-size=8g -v "${repo}:/workspace/Neural-SLAM" ans-env bash -c "$cmd 2>&1 | tail -22"
