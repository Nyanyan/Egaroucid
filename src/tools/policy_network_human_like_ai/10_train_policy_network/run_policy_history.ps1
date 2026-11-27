param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$BoardSplit,
    [Parameter(Mandatory=$true)][string]$RunDir,
    [int]$HistoryPlies = 5,
    [int]$TrainSamples = 1000000,
    [int]$ValSamples = 50000,
    [int]$TestSamples = 100000,
    [int]$Epochs = 10,
    [int]$BatchSize = 512,
    [int]$Seed = 613
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '1'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = "Othello policy | WTHOR history 0 vs $HistoryPlies"
$RunDir = [IO.Path]::GetFullPath($RunDir)
New-Item -ItemType Directory -Path $RunDir -Force | Out-Null
$logPath = Join-Path $RunDir 'run.log'
$exitPath = Join-Path $RunDir 'exit_code.txt'
$prepared = Join-Path $RunDir 'prepared'
$trained = Join-Path $RunDir 'models'
$taskExit = 1
$runLock = $null

function Invoke-PythonStep([string[]]$StepArguments) {
    $ErrorActionPreference = 'Continue'
    & $Python @StepArguments 2>&1 | Tee-Object -FilePath $logPath -Append
    $stepExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($stepExit -ne 0) { throw "Python step failed with exit code ${stepExit}: $($StepArguments[1])" }
}

try {
    $runLock = [IO.File]::Open((Join-Path $RunDir 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    Set-Content -LiteralPath $exitPath -Value 'running' -Encoding Ascii
    "$(Get-Date -Format o) | $BoardSplit | history 0 vs $HistoryPlies | $TrainSamples train, $ValSamples val, $TestSamples test | $Epochs epochs, batch $BatchSize, seed $Seed" |
        Tee-Object -FilePath $logPath -Append
    Write-Host 'Ctrl+C stops the run. Relaunch the same command to resume from the last saved epoch.'
    $prepareScript = Join-Path (Split-Path -Parent $PSScriptRoot) '00_data_processing\05_prepare_policy_history.py'
    Invoke-PythonStep @('-u', $prepareScript, '--board-split-dir', $BoardSplit, '--output-dir', $prepared,
        '--history-plies', $HistoryPlies, '--train-samples', $TrainSamples, '--val-samples', $ValSamples,
        '--test-samples', $TestSamples, '--seed', $Seed)
    $trainScript = Join-Path $PSScriptRoot 'train_policy_history.py'
    Invoke-PythonStep @('-u', $trainScript, '--dataset-dir', $prepared, '--output-dir', $trained,
        '--history-plies', $HistoryPlies, '--epochs', $Epochs, '--batch-size', $BatchSize, '--seed', $Seed,
        '--precision', 'mixed_float16', '--resume-training')
    $taskExit = 0
} catch {
    $_ | Out-String | Tee-Object -FilePath $logPath -Append
} finally {
    if ($null -ne $runLock) {
        Set-Content -LiteralPath $exitPath -Value $taskExit -Encoding Ascii
        $runLock.Dispose()
    }
    Write-Host "Exit code: $taskExit | Log: $logPath"
}
