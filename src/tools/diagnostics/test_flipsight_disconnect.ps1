#requires -Version 5.1
# Offline tests for the FlipSight fsdisconnect command against the local mock in mock_flipsight.ps1.
# Build a loopback-only engine first; it accepts only http://127.0.0.1:<port> and never reaches FlipSight:
#   clang++ -std=c++20 -O3 -DNDEBUG -static -DINCLUDE_GGS -DINCLUDE_FLIPSIGHT -DEGAROUCID_FLIPSIGHT_LOOPBACK_TEST
#     (plus the usual engine options) src/Egaroucid_for_Console.cpp -lws2_32 -lwinhttp -o bin/Egaroucid_fsdisc_loopback.exe
# Then run from Windows PowerShell 5.1:
#   powershell -NoProfile -ExecutionPolicy Bypass -File src/tools/diagnostics/test_flipsight_disconnect.ps1 -Engine bin/Egaroucid_fsdisc_loopback.exe
# test_flipsight_disconnect_console.ps1 checks the same exit with a real console as stdin (-Scenario Idle or Match).
param(
    [Parameter(Mandatory = $true)][string]$Engine,
    [string]$OutputRoot = (Join-Path ([IO.Path]::GetTempPath()) 'flipsight_disconnect_runs'),
    [string]$EvalFile
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'mock_flipsight.ps1')

$Engine = (Resolve-Path -LiteralPath $Engine).Path
if ($EvalFile) { $EvalFile = (Resolve-Path -LiteralPath $EvalFile).Path }
$runDir = Join-Path $OutputRoot ([Guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory -Path $runDir -Force
$runDir = (Resolve-Path -LiteralPath $runDir).Path
Write-Host "Mock test logs will be saved in $runDir"

function Get-SessionEvents([string]$LogPath) {
    if (-not (Test-Path -LiteralPath $LogPath -PathType Leaf)) { return }
    foreach ($line in Get-Content -LiteralPath $LogPath -Encoding UTF8) {
        # A read can overlap the last write. The next read sees the completed line.
        try { ConvertFrom-Json -InputObject $line -ErrorAction Stop } catch { }
    }
}

function Wait-MockCondition($Mock, $Process, [string]$Description, [scriptblock]$Predicate, [int]$Seconds = 15) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        Invoke-Mock $Mock
        if (& $Predicate) { return }
        if ($Process.HasExited) { throw "Engine exited before $Description (exit $($Process.ExitCode))" }
        Start-Sleep -Milliseconds 20
    } while ($timer.Elapsed.TotalSeconds -lt $Seconds)
    throw "Timed out waiting for $Description"
}

function Assert-Test([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
}

function Assert-EventOrder($Events, [string[]]$Expected) {
    $index = -1
    foreach ($name in $Expected) {
        $next = [Array]::IndexOf($Events, $name, $index + 1)
        if ($next -lt 0) { throw "Missing or out-of-order event $name" }
        $index = $next
    }
}

function Invoke-TestCase([string]$Scenario) {
    $caseDir = Join-Path $runDir $Scenario
    $null = New-Item -ItemType Directory -Path $caseDir
    $bookDir = Join-Path $caseDir 'book'
    $logPath = Join-Path $caseDir 'session.jsonl'
    $hasMatch = $Scenario -ne 'IdleFile'
    $loses = $Scenario -in @('Loss', 'LossDisabled')
    $usesLearner = $Scenario -in @('Loss', 'QueuedLoss')
    $initial = @()
    if ($hasMatch) { $initial += (New-MockMatch -123 $loses 'Wait') }
    if ($Scenario -eq 'QueuedLoss') { $initial += (New-MockMatch -124 $true 'Wait') }
    $mock = @{
        Listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
        Stream = $null; Connections = 0; Initial = $initial
        Commands = [Collections.Generic.List[object]]::new()
    }
    $process = [Diagnostics.Process]::new()
    $started = $false
    $stdout = $null
    $stderr = $null
    try {
        $mock.Listener.Start()
        $port = $mock.Listener.LocalEndpoint.Port
        $arguments = @('-flipsight', $script:MockCredential, '-flipsightapi', "http://127.0.0.1:$port/api",
            '-fsthread', '1', '-hash', '18', '-level', '1', '-nobook', '-fsnobook', '-flipsightnoponder',
            '-fsbookdir', $bookDir, '-fslogfile', $logPath)
        if (-not $usesLearner) { $arguments += '-fsnonewbook' }
        if ($EvalFile) { $arguments += @('-eval', $EvalFile) }
        $process.StartInfo.FileName = $Engine
        $process.StartInfo.WorkingDirectory = Split-Path -Parent $Engine
        $process.StartInfo.Arguments = ($arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
        $process.StartInfo.UseShellExecute = $false
        $process.StartInfo.RedirectStandardInput = $true
        $process.StartInfo.RedirectStandardOutput = $true
        $process.StartInfo.RedirectStandardError = $true
        $process.StartInfo.CreateNoWindow = $true
        $started = $process.Start()
        Assert-Test $started 'Could not start the loopback engine'
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()

        Wait-MockCondition $mock $process 'stream setup' {
            (@(Get-SessionEvents $logPath | Where-Object event -eq 'stream_connected').Count -eq 1) -and
            (@($mock.Commands | Where-Object action -eq 'agent_environment').Count -eq 1)
        } 60
        if ($hasMatch) {
            Wait-MockCondition $mock $process 'the initial match' {
                @(Get-SessionEvents $logPath | Where-Object event -eq 'match_started').Count -eq $initial.Count
            }
            if ($Scenario -eq 'QueuedLoss') {
                Send-MockMatch $mock -124 $true 'Play'
                Wait-MockCondition $mock $process 'the first match move' {
                    @($mock.Commands | Where-Object { $_.action -eq 'agent_move' -and $_.match_id -eq -124 }).Count -eq 1
                }
                Send-MockMatch $mock -124 $true 'Finished'
                Wait-MockCondition $mock $process 'the first loss to finish' {
                    @(Get-SessionEvents $logPath | Where-Object { $_.event -eq 'match_finished' -and $_.match_id -eq -124 }).Count -eq 1
                }
                Assert-Test (@(Get-SessionEvents $logPath | Where-Object event -eq 'book_generation_started').Count -eq 0) 'Learning started before the other match finished'
            }
            $process.StandardInput.WriteLine('unknown command')
            $process.StandardInput.WriteLine('fsdisconnect')
            $process.StandardInput.WriteLine('fsdisconnect')
            $process.StandardInput.Flush()
            Wait-MockCondition $mock $process 'the disconnect wait event' {
                @(Get-SessionEvents $logPath | Where-Object event -eq 'disconnect_waiting_for_match').Count -eq 1
            }
            Assert-Test (-not $process.HasExited) 'Engine exited with an unfinished match'
            Send-MockMatch $mock 900 $false 'Pending'
            Send-MockMatch $mock 901 $false 'Play'
            Send-MockMatch $mock -123 $loses 'Play'
            Wait-MockCondition $mock $process 'a post-command move in the existing match' {
                @($mock.Commands | Where-Object { $_.action -eq 'agent_move' -and $_.match_id -eq -123 }).Count -eq 1
            }
            Send-MockMatch $mock -123 $loses 'Finished'
        } else {
            $session = Get-SessionEvents $logPath | Where-Object event -eq 'session_started' | Select-Object -First 1
            $marker = $session.disconnect_request_file
            $null = New-Item -Path $marker -ItemType File
        }

        Wait-MockCondition $mock $process 'engine exit' { $process.HasExited } $(if ($usesLearner) { 250 } else { 10 })
        Invoke-Mock $mock
        $process.WaitForExit()
        Assert-Test ($process.ExitCode -eq 0) "Expected a clean exit, got $($process.ExitCode)"
        Assert-Test ($mock.Connections -eq 1) 'Unexpected stream connection count'
        $socket = $mock.Stream.Client
        Assert-Test ($socket.Poll(1000000, [Net.Sockets.SelectMode]::SelectRead) -and $socket.Available -eq 0) 'The event stream did not close'

        $records = @(Get-SessionEvents $logPath)
        $events = @($records | ForEach-Object { $_.event })
        $request = @($records | Where-Object event -eq 'disconnect_requested')
        Assert-Test ($request.Count -eq 1) 'Expected exactly one disconnect request'
        Assert-Test (@($mock.Commands | Where-Object action -eq 'agent_accept').Count -eq 0) 'Accepted a challenge after disconnect'
        Assert-Test (@($mock.Commands | Where-Object { $_.action -eq 'agent_move' -and $_.match_id -ge 0 }).Count -eq 0) 'Started a new match after disconnect'
        Assert-Test (@($events | Where-Object { $_ -in @('book_generation_failed', 'client_failed', 'invalid_server_state') }).Count -eq 0) 'Unexpected client or learner error'
        $expected = @('disconnect_requested')
        if ($hasMatch) {
            Assert-Test ($request[0].source -eq 'stdin') 'Wrong source for the stdin request'
            Assert-Test (@($mock.Commands | Where-Object { $_.action -eq 'agent_move' -and $_.match_id -eq -123 -and $_.move -eq 0 }).Count -eq 1) 'Wrong move in the original match'
            $expected += @('disconnect_waiting_for_match', 'match_finished')
        } else {
            Assert-Test ($request[0].source -eq 'file') 'Wrong source for the marker request'
            Assert-Test (-not (Test-Path -LiteralPath $marker)) 'The marker file was not consumed'
            Assert-Test ('disconnect_waiting_for_match' -notin $events) 'Idle exit waited for a match'
        }
        if ($usesLearner) { $expected += 'disconnect_book_pending' }
        $expected += 'disconnected'
        if ($usesLearner) {
            $endEvents = @($events | Where-Object { $_ -in @('book_generation_finished', 'book_generation_question', 'book_generation_skipped') })
            Assert-Test ($endEvents.Count -eq 1) 'Expected exactly one book-generation outcome'
            $lossId = if ($Scenario -eq 'QueuedLoss') { -124 } else { -123 }
            $archived = @(foreach ($file in Get-ChildItem -LiteralPath $bookDir -Filter '*.learning.json') {
                $archive = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json
                $archive.records.PSObject.Properties.Name | Where-Object { $_.StartsWith("[$lossId,") }
            })
            Assert-Test ($archived.Count -eq 1) 'Expected one persisted record for the loss'
            $expected += @('book_generation_started', $endEvents[0])
        } else {
            Assert-Test (@($events | Where-Object { $_ -like 'book_generation_*' -or $_ -eq 'disconnect_book_pending' }).Count -eq 0) 'Unexpected book work'
        }
        $expected += 'stopped'
        Assert-EventOrder $events $expected
        Write-Host "PASS $Scenario"
    } finally {
        $mock.Listener.Stop()
        if ($mock.Stream) { $mock.Stream.Dispose() }
        if ($started) {
            if (-not $process.HasExited) { $process.Kill() }
            $process.WaitForExit()
            if ($stdout) { [IO.File]::WriteAllText((Join-Path $caseDir 'stdout.txt'), $stdout.GetAwaiter().GetResult()) }
            if ($stderr) { [IO.File]::WriteAllText((Join-Path $caseDir 'stderr.txt'), $stderr.GetAwaiter().GetResult()) }
        }
        $process.Dispose()
    }
}

foreach ($scenario in @('IdleFile', 'Win', 'Loss', 'LossDisabled', 'QueuedLoss')) {
    Invoke-TestCase $scenario
}
