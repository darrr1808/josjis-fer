# Seed-42 chain: stress features -> train E1..E6 (with --resume auto) -> eval each finished run.
# Launch detached:  Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\run_seed42.ps1' -WindowStyle Hidden
# Log: runs\chain_seed42.log   per-run output: runs\logs\<exp>_s42.log

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force runs\logs | Out-Null
$chain = Join-Path $root 'runs\chain_seed42.log'

function Log([string]$m) { "$(Get-Date -Format s) $m" | Add-Content -Path $chain -Encoding utf8 }

Log 'chain start'

foreach ($c in 'gamma2.5', 'gamma3.5', 'gamma0.4', 'occl_eyes', 'occl_mouth') {
    $f = "cache\stress\rafdb_mediapipe_$c.parquet"
    if (Test-Path $f) { Log "stress $c exists, skip"; continue }
    & $py scripts\extract_mediapipe.py --stress $c *>> "runs\logs\extract_$c.log"
    Log "stress $c exit $LASTEXITCODE"
}

$configs = @(
    'configs\e1_resnet18_rgb.yaml',
    'configs\e2_mp_mlp.yaml',
    'configs\e3_mod_resnet18_rgb.yaml',
    'configs\e4_concat_fusion.yaml',
    'configs\e5_ug_dsf.yaml',
    'configs\e6_ug_dsf_noise10.yaml',
    'configs\e6_ug_dsf_noise20.yaml',
    'configs\e6_resnet18_noise10.yaml',
    'configs\e6_resnet18_noise20.yaml'
)

foreach ($cfg in $configs) {
    $exp = [IO.Path]::GetFileNameWithoutExtension($cfg)
    $log = "runs\logs\${exp}_s42.log"
    $ok = $false
    for ($try = 1; $try -le 3 -and -not $ok; $try++) {
        Log "$exp attempt $try"
        & $py train.py --config $cfg --seed 42 --plain --resume auto *>> $log
        $code = $LASTEXITCODE
        Log "$exp train exit $code"
        if ($code -eq 0) { $ok = $true }
    }
    if (-not $ok) { Log "$exp FAILED after 3 attempts, see $log"; continue }
    & $py eval.py --run "runs\${exp}_s42" *>> "runs\logs\${exp}_s42_eval.log"
    Log "$exp eval exit $LASTEXITCODE"
}

Log 'chain end'
