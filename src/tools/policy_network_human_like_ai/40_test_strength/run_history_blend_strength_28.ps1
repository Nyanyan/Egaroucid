param(
    [string]$Python = 'python',
    [switch]$Start,
    [switch]$Finalize
)

$ErrorActionPreference = 'Stop'
if ($Start -eq $Finalize) {
    throw 'Specify -Start to run or resume the 53 added pairs, or -Finalize to analyze the completed 28-policy tournament.'
}
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$workspace = Split-Path -Parent $repo
$OutputDir = Join-Path $workspace 'experiment_bat/20261128_history_5_xot_round_robin_28'
[IO.Directory]::CreateDirectory($OutputDir) | Out-Null
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
if ($Finalize) {
    $host.UI.RawUI.WindowTitle = 'Othello | History-5 Elo and agreement (28 policies)'
    $env:OPENBLAS_NUM_THREADS = '1'
    $runArgs = @('-u', '../50_rating_vs_human_match/finalize_history_blend_strength.py',
                 '--expanded', '--update-readme', '--output-dir', $OutputDir)
    $log = Join-Path $OutputDir 'elo_console.log'
    $exitFile = Join-Path $OutputDir 'elo_console_exit_code.txt'
    $message = '28 policies | Elo with 20,000 bootstrap replicates and agreement figures'
} else {
    $host.UI.RawUI.WindowTitle = 'Othello | History-5 XOT extension (53 new pairs)'
    $env:TF_FORCE_GPU_ALLOW_GROWTH = 'true'
    $runArgs = @('-u', 'run_history_blend_strength_28.py', '--start', '--resume', '--output-dir', $OutputDir)
    $log = Join-Path $OutputDir 'console.log'
    $exitFile = Join-Path $OutputDir 'console_exit_code.txt'
    $message = '26 existing and 2 added policies | 2,650 new sets (5,300 games)'
}
"$(Get-Date -Format o) | $message | Console PID $PID" | Tee-Object -FilePath $log -Append
$ErrorActionPreference = 'Continue'
& $Python @runArgs 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
"$(Get-Date -Format o) | Python exit code $code" | Tee-Object -FilePath $log -Append
Set-Content -Encoding Ascii -LiteralPath $exitFile -Value $code
if ($code -ne 0) {
    throw "Python exited with code $code. See $log"
}
