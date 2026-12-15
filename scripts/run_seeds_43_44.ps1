# Seeds 43 and 44 for E1-E5, then the slow E1c (ConvNeXt-T, seed 42) last. Skips runs with DONE, resumes with --resume auto.
# Started by Windows Task Scheduler task 'josjis_fer_seed42_rest' (also at every logon). Log: runs\chain_seeds.log

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force runs\logs | Out-Null
$chain = Join-Path $root 'runs\chain_seeds.log'
function Log([string]$m) { "$(Get-Date -Format s) $m" | Add-Content -Path $chain -Encoding utf8 }

$created = $false
$script:mutex = New-Object System.Threading.Mutex($true, 'Global\josjis_fer_seeds', [ref]$created)
if (-not $created) { Log 'another chain already running, exit'; exit 0 }

Add-Type -Namespace Win -Name Power -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win.Power]::SetThreadExecutionState(0x80000001)
Log 'seeds chain start, wake lock on'

$jobs = @()
foreach ($seed in 43, 44) {
    foreach ($cfg in 'e1_resnet18_rgb','e2_mp_mlp','e3_mod_resnet18_rgb','e4_concat_fusion','e5_ug_dsf') {
        $jobs += ,@($cfg, $seed)
    }
}
$jobs += ,@('e1_convnext_tiny_rgb', 42)

foreach ($j in $jobs) {
    $exp = $j[0]; $seed = $j[1]
    $rundir = "runs\${exp}_s$seed"
    $log = "runs\logs\${exp}_s$seed.log"
    $ok = Test-Path "$rundir\DONE"
    if ($ok) { Log "$exp s$seed already DONE, skip train" }
    for ($try = 1; $try -le 3 -and -not $ok; $try++) {
        Log "$exp s$seed attempt $try"
        & $py train.py --config "configs\$exp.yaml" --seed $seed --plain --resume auto *>> $log
        $code = $LASTEXITCODE
        Log "$exp s$seed train exit $code"
        if ($code -eq 0) { $ok = $true }
    }
    if (-not $ok) { Log "$exp s$seed FAILED after 3 attempts, see $log"; continue }
    if (-not (Test-Path "$rundir\eval.json")) {
        & $py eval.py --run $rundir *>> "runs\logs\${exp}_s${seed}_eval.log"
        Log "$exp s$seed eval exit $LASTEXITCODE"
    }
}
Log 'seeds chain end'
