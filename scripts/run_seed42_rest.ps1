# Seed-42 remaining runs: E6 x4, then E1b, E1c. Skips runs that already have DONE. Resumes with --resume auto.
# Launch detached:  Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\run_seed42_rest.ps1' -WindowStyle Hidden
# Log: runs\chain_seed42_rest.log   per-run output: runs\logs\<exp>_s42.log

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force runs\logs | Out-Null
$chain = Join-Path $root 'runs\chain_seed42_rest.log'

function Log([string]$m) { "$(Get-Date -Format s) $m" | Add-Content -Path $chain -Encoding utf8 }

Log 'rest chain start'

# Single instance: exit if another copy of this chain already runs.
$created = $false
$script:mutex = New-Object System.Threading.Mutex($true, 'Global\josjis_fer_seed42_rest', [ref]$created)
if (-not $created) { Log 'another chain already running, exit'; exit 0 }

# Keep Windows awake while this script runs (released when the script ends).
Add-Type -Namespace Win -Name Power -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win.Power]::SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
Log 'wake lock on'

$configs = @(
    'configs\e6_ug_dsf_noise10.yaml',
    'configs\e6_ug_dsf_noise20.yaml',
    'configs\e6_resnet18_noise10.yaml',
    'configs\e6_resnet18_noise20.yaml',
    'configs\e1_mobilenetv3_rgb.yaml',
    'configs\e1_convnext_tiny_rgb.yaml'
)

foreach ($cfg in $configs) {
    $exp = [IO.Path]::GetFileNameWithoutExtension($cfg)
    $rundir = "runs\${exp}_s42"
    $log = "runs\logs\${exp}_s42.log"
    $ok = Test-Path "$rundir\DONE"
    if ($ok) { Log "$exp already DONE, skip train" }
    for ($try = 1; $try -le 3 -and -not $ok; $try++) {
        Log "$exp attempt $try"
        & $py train.py --config $cfg --seed 42 --plain --resume auto *>> $log
        $code = $LASTEXITCODE
        Log "$exp train exit $code"
        if ($code -eq 0) { $ok = $true }
    }
    if (-not $ok) { Log "$exp FAILED after 3 attempts, see $log"; continue }
    if (-not (Test-Path "$rundir\eval.json")) {
        & $py eval.py --run $rundir *>> "runs\logs\${exp}_s42_eval.log"
        Log "$exp eval exit $LASTEXITCODE"
    }
}

Log 'rest chain end'
