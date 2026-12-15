# Detached / Windows Task Scheduler wrapper for scripts\run_hermes_queue.py.
# Prevents duplicate queue instances via a global Mutex and keeps the system awake.
# Cleanly honours train.py exit code 3 (control.py stop) without retrying.

param(
    [switch]$IncludeTier2,
    [switch]$StageAOnly
)

$ErrorActionPreference = 'Continue'
$env:PYTHONPATH = $null
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force (Join-Path $root 'runs\logs') | Out-Null
$qlog = Join-Path $root 'runs\logs\hermes_queue.log'

function Log([string]$m) { "$(Get-Date -Format s) $m" | Add-Content -Path $qlog -Encoding utf8 }

$created = $false
$script:mutex = New-Object System.Threading.Mutex($true, 'Global\josjis_fer_hermes_queue', [ref]$created)
if (-not $created) {
    Log 'another hermes queue already running, exiting'
    exit 0
}

Add-Type -Namespace Win -Name Power -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win.Power]::SetThreadExecutionState(0x80000001)
Log 'hermes queue start, wake lock on'

$pyArgs = @('scripts\run_hermes_queue.py', '--resume', 'auto')
if ($IncludeTier2) { $pyArgs += '--include-tier2' }
if ($StageAOnly) { $pyArgs += '--stage-a-only' }

& $py @pyArgs *>> $qlog
$code = $LASTEXITCODE
Log "hermes queue finished with exit code $code"

[void][Win.Power]::SetThreadExecutionState(0x80000000)
$script:mutex.ReleaseMutex() | Out-Null
exit $code
