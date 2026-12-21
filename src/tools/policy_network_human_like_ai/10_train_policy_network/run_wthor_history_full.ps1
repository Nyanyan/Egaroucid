param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$NormalRun,
    [Parameter(Mandatory=$true)][string]$MistakeRun,
    [Parameter(Mandatory=$true)][string]$LossTest,
    [Parameter(Mandatory=$true)][string]$RunDir,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '1'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = 'WTHOR | 5 placements | Normal then loss >= 2'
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

function Assert-AvailableGpu {
    [xml]$smi = (nvidia-smi -q -x | Out-String)
    if ($LASTEXITCODE -ne 0 -or -not $smi.nvidia_smi_log.gpu) { throw 'Cannot read GPU status' }
    $report = foreach ($gpu in $smi.nvidia_smi_log.gpu) {
        foreach ($process in $gpu.processes.process_info) {
            if ($process.type -eq 'C' -or $process.process_name -match 'python|blender|ollama|ffmpeg|julia|matlab|wslhost|vmmem') {
                "$($process.pid) $($process.type) $($process.process_name)"
            }
        }
    }
    if ($report) { throw "Other GPU workloads are active: $($report -join '; ')" }
    nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv |
        Tee-Object -FilePath $logPath -Append
}

try {
    $runLock = [IO.File]::Open((Join-Path $RunDir 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    Set-Content -LiteralPath $exitPath -Value 'running' -Encoding Ascii
    "$(Get-Date -Format o) | 12-channel normal then loss >=2 | smoke=$Smoke | $RunDir" |
        Tee-Object -FilePath $logPath -Append
    Write-Host 'Ctrl+C stops this run. Relaunch the same command to resume from the last saved epoch.'
    Assert-AvailableGpu
    $flags = @()
    if ($Smoke) { $flags += '--smoke' }
    $prepareScript = Join-Path (Split-Path -Parent $PSScriptRoot) '00_data_processing\06_prepare_wthor_history_full.py'
    $prepareArgs = @('-u', $prepareScript, '--normal-run', $NormalRun, '--mistake-run', $MistakeRun,
        '--loss-test', $LossTest, '--output-dir', $prepared) + $flags
    Invoke-PythonStep $prepareArgs
    Assert-AvailableGpu
    $trainScript = Join-Path $PSScriptRoot 'train_wthor_history_full.py'
    $trainArgs = @('-u', $trainScript, '--dataset-dir', $prepared, '--output-dir', $trained, '--resume-training') + $flags
    Invoke-PythonStep $trainArgs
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
