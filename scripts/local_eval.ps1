# Local evaluation in the ans-env Docker image (laptop, 8 GB Docker RAM).
# Runs 1 episode in each of the 14 val_mt scenes, as three batches
# (val_mt_a = 7 scenes, val_mt_b1 = 4, val_mt_b2 = 3: the larger scenes do not fit 7 at once), 1000 steps each.
# Usage (from the Neural-SLAM folder):
#   powershell -File scripts/local_eval.ps1 <exp_name> [extra main.py args...]
# Results: runs/dump/<exp>_{a,b1,b2}, runs/models/<exp>_{a,b1,b2}/train.log
param([Parameter(Mandatory=$true)][string]$Exp,
      [Parameter(ValueFromRemainingArguments=$true)][string[]]$Extra)
$repo = Split-Path -Parent $PSScriptRoot
$extraStr = ($Extra -join ' ')
$batches = @{ a = 7; b1 = 4; b2 = 3 }
# Set $env:PARTS = 'b1,b2' to run only some batches.
$parts = if ($env:PARTS) { $env:PARTS -split ',' } else { 'a','b1','b2' }
foreach ($part in $parts) {
    $cmd = "python main.py --split val_mt_$part --eval 1 --auto_gpu_config 0 -n $($batches[$part]) " +
           "--num_episodes 1 --max_episode_length 1000 " +
           "--train_global 0 --train_local 0 --train_slam 0 " +
           "--load_global pretrained_models/model_best.global " +
           "--load_local pretrained_models/model_best.local " +
           "--load_slam pretrained_models/model_best.slam " +
           "--print_images 0 --log_interval 100 " +
           "--dump_location ./runs --exp_name ${Exp}_$part " +
           "--dyn_mode known --dyn_block 1 -withRendering --num_dyn_obj 1 " +
           "--dyn_traj_dir ./runs/dyn_traj $extraStr"
    Write-Host "=== $Exp batch $part ==="
    docker run --rm --gpus all --shm-size=8g -v "${repo}:/workspace/Neural-SLAM" ans-env bash -c "$cmd 2>&1 | tail -40"
}
