#requires -Version 5.1
# The engine runs with a real console as stdin, as when a bot launcher runs "& $exe" inside a console
# window. The disconnect comes through the request file, so the stdin reader stays blocked in ReadFile on
# the console and must be cancelled at exit. See test_flipsight_disconnect.ps1 for the loopback build.
param(
    [Parameter(Mandatory = $true)][string]$Engine,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [ValidateSet('Idle', 'Match')][string]$Scenario = 'Idle'
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'mock_flipsight.ps1')
$Engine = (Resolve-Path -LiteralPath $Engine).Path
$null = New-Item -ItemType Directory -Force $OutDir
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path

function Get-Ev([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) { try { ConvertFrom-Json -InputObject $line -ErrorAction Stop } catch { } }
}
function Wait-For($Mock, $Proc, [string]$What, [scriptblock]$Pred, [int]$Seconds = 30) {
    $t = [Diagnostics.Stopwatch]::StartNew()
    do {
        Invoke-Mock $Mock
        if (& $Pred) { return }
        if ($Proc.HasExited) { throw "Engine exited before $What (exit $($Proc.ExitCode))" }
        Start-Sleep -Milliseconds 20
    } while ($t.Elapsed.TotalSeconds -lt $Seconds)
    throw "Timed out waiting for $What"
}

$log = Join-Path $OutDir 'session.jsonl'
$book = Join-Path $OutDir 'book'
$initial = @()
if ($Scenario -eq 'Match') { $initial += (New-MockMatch -123 $false 'Wait') }
$mock = @{
    Listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    Stream = $null; Connections = 0; Initial = $initial
    Commands = [Collections.Generic.List[object]]::new()
}
$proc = $null
$result = 'FAIL'
try {
    $mock.Listener.Start()
    $port = $mock.Listener.LocalEndpoint.Port
    $a = @('-flipsight', $script:MockCredential, '-flipsightapi', "http://127.0.0.1:$port/api",
        '-fsthread', '1', '-hash', '18', '-level', '1', '-nobook', '-fsnobook', '-flipsightnoponder', '-fsnonewbook',
        '-fsbookdir', $book, '-fslogfile', $log)
    $argline = ($a | ForEach-Object { '"' + $_ + '"' }) -join ' '
    # No redirection and no -NoNewWindow: the engine gets its own console, so its stdin is a console handle.
    $proc = Start-Process -FilePath $Engine -ArgumentList $argline -WorkingDirectory (Split-Path -Parent $Engine) -PassThru
    $null = $proc.Handle
    Wait-For $mock $proc 'stream setup' {
        (@(Get-Ev $log | Where-Object event -eq 'stream_connected').Count -eq 1) -and
        (@($mock.Commands | Where-Object action -eq 'agent_environment').Count -eq 1)
    } 60
    if ($Scenario -eq 'Match') {
        Wait-For $mock $proc 'the initial match' { @(Get-Ev $log | Where-Object event -eq 'match_started').Count -eq 1 }
    }
    Start-Sleep -Milliseconds 500
    $marker = (Get-Ev $log | Where-Object event -eq 'session_started' | Select-Object -First 1).disconnect_request_file
    $null = New-Item -Path $marker -ItemType File
    $sw = [Diagnostics.Stopwatch]::StartNew()
    if ($Scenario -eq 'Match') {
        Wait-For $mock $proc 'the disconnect wait event' { @(Get-Ev $log | Where-Object event -eq 'disconnect_waiting_for_match').Count -eq 1 }
        if ($proc.HasExited) { throw 'Engine exited with an unfinished match' }
        Send-MockMatch $mock -123 $false 'Play'
        Wait-For $mock $proc 'the move' { @($mock.Commands | Where-Object { $_.action -eq 'agent_move' -and $_.match_id -eq -123 }).Count -eq 1 }
        Send-MockMatch $mock -123 $false 'Finished'
        $sw.Restart()
    }
    $t = [Diagnostics.Stopwatch]::StartNew()
    while (-not $proc.HasExited -and $t.Elapsed.TotalSeconds -lt 20) { Invoke-Mock $mock; Start-Sleep -Milliseconds 20 }
    $exitSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    if (-not $proc.HasExited) { throw "HANG: the engine did not exit within 20 s after the disconnect could finish" }
    $proc.WaitForExit()
    $events = @(Get-Ev $log | ForEach-Object { $_.event })
    $req = @(Get-Ev $log | Where-Object event -eq 'disconnect_requested')
    if ($proc.ExitCode -ne 0) { throw "exit code $($proc.ExitCode)" }
    if ($req.Count -ne 1 -or $req[0].source -ne 'file') { throw 'expected one file request' }
    if (Test-Path -LiteralPath $marker) { throw 'marker not consumed' }
    if ('disconnected' -notin $events -or 'stopped' -notin $events) { throw 'missing disconnected/stopped events' }
    $sock = $mock.Stream.Client
    if (-not ($sock.Poll(1000000, [Net.Sockets.SelectMode]::SelectRead) -and $sock.Available -eq 0)) { throw 'stream not closed' }
    $result = "PASS console-$Scenario exit=0 seconds_to_exit=$exitSec events=" + ($events -join ',')
} catch {
    $result = "FAIL console-$Scenario " + $_.Exception.Message
} finally {
    $mock.Listener.Stop()
    if ($mock.Stream) { $mock.Stream.Dispose() }
    if ($proc -and -not $proc.HasExited) { $proc.Kill(); $proc.WaitForExit() }
}
$result
