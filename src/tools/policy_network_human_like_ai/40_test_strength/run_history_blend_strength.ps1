param(
    [string]$Python = 'python',
    [string]$OutputDir,
    [switch]$Resume,
    [switch]$Finalize
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../..')).Path
$workspace = Split-Path -Parent $repo
if (-not $OutputDir) {
    $OutputDir = Join-Path $workspace 'experiment_bat/20261128_history_5_xot_round_robin'
}
$OutputDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
[IO.Directory]::CreateDirectory($OutputDir) | Out-Null
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
if ($Finalize) {
    if ($Resume) {
        throw 'Specify -Resume for the tournament or -Finalize for Elo and figures.'
    }
    $host.UI.RawUI.WindowTitle = 'Othello | History-5 Elo and agreement figures'
    $env:OPENBLAS_NUM_THREADS = '1'
    $runArgs = @('-u', '../50_rating_vs_human_match/finalize_history_blend_strength.py',
                 '--output-dir', $OutputDir, '--update-readme')
    $log = Join-Path $OutputDir 'elo_console.log'
    $exitFile = Join-Path $OutputDir 'elo_console_exit_code.txt'
    $started = "$(Get-Date -Format o) | Elo (20,000 bootstrap draws) and 10 figures | Console PID $PID"
} else {
    $host.UI.RawUI.WindowTitle = 'Othello | History-5 XOT round robin (26 policies)'
    $referencePath = Join-Path $workspace 'experiment_bat/20261127_wthor_history_5_blend_disc_loss/identity.json'
    $reference = Get-Content -LiteralPath $referencePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $engine = Join-Path $repo 'bin/versions/Egaroucid_for_Console_7_8_1_Windows_SIMD'
    $resources = @('Egaroucid_for_Console_7_8_1_SIMD.exe', 'resources/eval.egev2',
                   'resources/eval_move_ordering_end.egev', 'resources/hash/hash25.eghs')
    foreach ($resource in $resources) {
        $name = Split-Path -Leaf $resource
        $actual = (Get-FileHash -LiteralPath (Join-Path $engine $resource) -Algorithm SHA256).Hash
        if ($actual -ne $reference.engine.$name) {
            throw "Engine resource differs from the agreement evaluation: $name"
        }
    }
    $env:TF_FORCE_GPU_ALLOW_GROWTH = 'true'
    $runArgs = @('-u', 'run_history_blend_strength.py', '--start', '--output-dir', $OutputDir)
    if ($Resume) {
        $runArgs += '--resume'
    }
    $log = Join-Path $OutputDir 'console.log'
    $exitFile = Join-Path $OutputDir 'console_exit_code.txt'
    $started = "$(Get-Date -Format o) | 26 policies, 325 pairs, 50 sets per pair, 32,500 games | Console PID $PID | resume=$Resume"
}
$started | Tee-Object -FilePath $log -Append
$ErrorActionPreference = 'Continue'
& $Python @runArgs 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
"$(Get-Date -Format o) | Python exit code $code" | Tee-Object -FilePath $log -Append
Set-Content -Encoding Ascii -LiteralPath $exitFile -Value $code
if ($code -ne 0) {
    throw "Python exited with code $code. See $log"
}
