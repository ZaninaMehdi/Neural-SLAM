# Step 3: lambda sweep on Elmira (val_mt_elmira = Elmira only), 2 episodes,
# 1000 steps, with frames saved. One run per lambda, sequential.
# Usage (from the Neural-SLAM folder): powershell -File scripts/elmira_lambda_sweep.ps1 [lambdas...]
param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Lambdas)
if (-not $Lambdas) { $Lambdas = '1.0','0.99','0.98','0.95','0.90' }
$repo = Split-Path -Parent $PSScriptRoot
foreach ($l in $Lambdas) {
    $exp = "elmira_lam" + ($l -replace '\.', '')
    Write-Host "=== lambda $l -> $exp ==="
    $cmd = "python main.py --split val_mt_elmira --eval 1 --auto_gpu_config 0 -n 1 " +
           "--num_episodes 2 --max_episode_length 1000 " +
           "--train_global 0 --train_local 0 --train_slam 0 " +
           "--load_global pretrained_models/model_best.global " +
           "--load_local pretrained_models/model_best.local " +
           "--load_slam pretrained_models/model_best.slam " +
           "--print_images 1 --log_interval 100 " +
           "--dump_location ./runs --exp_name $exp " +
           "--dyn_mode known --dyn_block 1 -withRendering --num_dyn_obj 1 " +
           "--dyn_traj_dir ./runs/dyn_traj --map_decay $l"
    docker run --rm --gpus all --shm-size=8g -v "${repo}:/workspace/Neural-SLAM" ans-env bash -c "$cmd 2>&1 | tail -22"
}
