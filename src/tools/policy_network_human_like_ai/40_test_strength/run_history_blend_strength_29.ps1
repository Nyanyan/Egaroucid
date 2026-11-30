param(
    [string]$Python = 'python',
    [switch]$Start,
    [switch]$Finalize
)

$ErrorActionPreference = 'Stop'
if ($Start -eq $Finalize) {
    throw 'Specify -Start to run or resume the 55 new pairs, or -Finalize to analyze the completed 29-policy tournament.'
}
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$workspace = Split-Path -Parent $repo
$output = Join-Path $workspace 'experiment_bat/20261130_history_5_xot_round_robin_29'
[IO.Directory]::CreateDirectory($output) | Out-Null
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
if ($Finalize) {
    $Host.UI.RawUI.WindowTitle = 'Othello | Elo and agreement (29 policies)'
    $env:OPENBLAS_NUM_THREADS = '1'
    $runArgs = @('-u', '../50_rating_vs_human_match/finalize_history_blend_strength.py',
                 '--selected', '--update-readme', '--output-dir', $output)
    $log = Join-Path $output 'elo_console.log'
    $exitFile = Join-Path $output 'elo_console_exit_code.txt'
    $message = '29 policies | Elo with 20,000 bootstrap replicates and agreement figures'
} else {
    $Host.UI.RawUI.WindowTitle = 'Othello | XOT extension (55 new pairs)'
    $env:TF_FORCE_GPU_ALLOW_GROWTH = 'true'
    $runArgs = @('-u', 'run_history_blend_strength_29.py', '--start', '--resume', '--output-dir', $output)
    $log = Join-Path $output 'console.log'
    $exitFile = Join-Path $output 'console_exit_code.txt'
    $message = '27 retained and 2 added policies | 2,750 new sets (5,500 games)'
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
