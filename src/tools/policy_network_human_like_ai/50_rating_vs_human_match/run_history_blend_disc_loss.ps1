param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$RunDir,
    [int]$Workers = 0
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = 'History 5 | Policy agreement and mean disc loss'
$RunDir = [IO.Path]::GetFullPath($RunDir)
New-Item -ItemType Directory -Path $RunDir -Force | Out-Null
$log = Join-Path $RunDir 'run.log'
$exitPath = Join-Path $RunDir 'exit_code.txt'
$lock = $null
$code = 1
try {
    $lock = [IO.File]::Open((Join-Path $RunDir 'run.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    Set-Content -LiteralPath $exitPath -Value 'running' -Encoding Ascii
    [xml]$gpu = (nvidia-smi -q -x | Out-String)
    if ($LASTEXITCODE -ne 0 -or -not $gpu.nvidia_smi_log.gpu) { throw 'GPU status unavailable' }
    $other = @($gpu.nvidia_smi_log.gpu.processes.process_info | Where-Object {
        $_.type -eq 'C' -or $_.process_name -match 'python|blender|ollama|ffmpeg|matlab|vmmem'
    })
    if ($other.Count) { throw "Other GPU work active: $($other.pid -join ', ')" }
    "$(Get-Date -Format o) | 26 policies, 10 paper cohorts, 7x10k L21-loss cohort" | Tee-Object -FilePath $log -Append
    Write-Host 'Ctrl+C stops this run. Relaunch with the same arguments to reuse committed searches and NN outputs.'
    $command = @('-u', (Join-Path $PSScriptRoot 'run_history_blend_disc_loss.py'), '--output', $RunDir)
    if ($Workers -gt 0) { $command += @('--workers', $Workers) }
    $ErrorActionPreference = 'Continue'
    & $Python @command 2>&1 | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
} catch {
    $_ | Out-String | Tee-Object -FilePath $log -Append
} finally {
    if ($null -ne $lock) {
        Set-Content -LiteralPath $exitPath -Value $code -Encoding Ascii
        $lock.Dispose()
    }
    Write-Host "Exit code: $code | Log: $log"
}
