# Run scripts/local_eval.ps1 batch by batch; re-run a batch (up to 3 tries)
# if it crashed (no dyn_contact_runs.txt), e.g. a worker dying at startup.
# Usage: powershell -File scripts/run_retry.ps1 <exp> <parts e.g. a,b1,b2> [extra args...]
param([Parameter(Mandatory=$true)][string]$Exp, [string]$Parts,
      [Parameter(ValueFromRemainingArguments=$true)][string[]]$Extra)
foreach ($p in ($Parts -split ',')) {
    for ($try = 1; $try -le 3; $try++) {
        $out = "runs/dump/${Exp}_$p/dyn_contact_runs.txt"
        if (Test-Path $out) { break }
        Remove-Item -Recurse -Force "runs/dump/${Exp}_$p" -ErrorAction SilentlyContinue
        Write-Host "=== $Exp $p try $try ==="
        $env:PARTS = $p
        & powershell -File scripts/local_eval.ps1 $Exp @Extra
    }
}
Remove-Item Env:PARTS -ErrorAction SilentlyContinue
