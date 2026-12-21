# Local FlipSight API v2 fixture for Windows PowerShell 5.1.
$script:HttpLineEnd = [string][char]13 + [char]10
$script:MockCredential = 'fsdisconnect-mock'

function Send-MockBytes($Client, [string]$Text) {
    $bytes = [Text.Encoding]::UTF8.GetBytes($Text)
    $Client.GetStream().Write($bytes, 0, $bytes.Length)
}

function Read-MockRequest($Client) {
    $stream = $Client.GetStream()
    $stream.ReadTimeout = 3000
    $stream.WriteTimeout = 3000
    $head = [Text.StringBuilder]::new()
    do {
        $byte = $stream.ReadByte()
        if ($byte -lt 0 -or $head.Length -ge 16384) { throw 'Incomplete mock HTTP header' }
        [void]$head.Append([char]$byte)
    } until ($head.Length -ge 4 -and $head.ToString($head.Length - 4, 4) -eq ($script:HttpLineEnd * 2))
    $headers = $head.ToString()
    if ($headers -notmatch ('(?im)^Authorization: Bearer ' + [regex]::Escape($script:MockCredential) + '\r?$')) {
        throw 'Mock received an unexpected credential'
    }
    $firstLine = ($headers -split $script:HttpLineEnd)[0]
    $body = $null
    if ($headers -match '(?im)^Content-Length: ([0-9]+)\r?$') {
        $length = [int]$Matches[1]
        if ($length -gt 16384) { throw 'Mock request body is too large' }
        if ($length -gt 0) {
            $bytes = [byte[]]::new($length)
            $offset = 0
            while ($offset -lt $length) {
                $count = $stream.Read($bytes, $offset, $length - $offset)
                if ($count -eq 0) { throw 'Incomplete mock HTTP body' }
                $offset += $count
            }
            $body = [Text.Encoding]::UTF8.GetString($bytes) | ConvertFrom-Json
        }
    }
    return @{ FirstLine = $firstLine; Body = $body }
}

function Send-MockEvent($Mock, [hashtable]$Event) {
    $Event.server_now_ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $line = $Event | ConvertTo-Json -Depth 20 -Compress
    Send-MockBytes $Mock.Stream ($line + [char]10)
}

function Invoke-Mock($Mock) {
    $eol = $script:HttpLineEnd
    while ($Mock.Listener.Pending()) {
        $client = $Mock.Listener.AcceptTcpClient()
        $client.NoDelay = $true
        $keepStream = $false
        try {
            $request = Read-MockRequest $client
            if ($request.FirstLine -match '^GET /flipsight_api/bot-stream\?state=1&moves=1 HTTP/1\.[01]$') {
                $Mock.Connections++
                if ($Mock.Connections -ne 1) { throw 'The mock received an unexpected stream reconnect' }
                $Mock.Stream = $client
                $keepStream = $true
                Send-MockBytes $client ("HTTP/1.1 200 OK${eol}Content-Type: application/x-ndjson${eol}Connection: close${eol}${eol}")
                Send-MockEvent $Mock @{ type = 'hello'; api = 2; moves = $true; bot_id = 1 }
                Send-MockEvent $Mock @{ type = 'state'; view = 'agent'; bot = @{ id = 1; max_games = 8 }; matches = $Mock.Initial }
            } elseif ($request.FirstLine -match '^POST /api HTTP/1\.[01]$') {
                $Mock.Commands.Add($request.Body)
                $reply = '{"ok":true}'
                Send-MockBytes $client ("HTTP/1.1 200 OK${eol}Content-Type: application/json${eol}Content-Length: " +
                    $reply.Length + "${eol}Connection: close${eol}${eol}" + $reply)
            } else {
                throw "Unexpected mock request $($request.FirstLine)"
            }
        } finally {
            if (-not $keepStream) { $client.Dispose() }
        }
    }
}

function New-MockMatch([long]$Id, [bool]$Loss, [string]$Phase) {
    # Index 0 is empty. White has to pass. Black can fill the last square by flipping index 1.
    $board = [int[]]::new(64)
    for ($i = 0; $i -lt 64; $i++) { $board[$i] = if ($Loss) { 2 } else { 1 } }
    $board[0] = 0; $board[1] = 2; $board[2] = 1
    $status = if ($Phase -eq 'Finished') { 'finished' } elseif ($Phase -eq 'Pending') { 'pending' } else { 'running' }
    $leg = @{
        board = $board; status = 'active'; black_participant = 0; turn = 2;
        revision = 1; clocks_ms = @(60000, 60000); history = @()
        legal_moves = @(); turn_started_ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    }
    if ($Phase -eq 'Play' -or $Phase -eq 'Finished') {
        $leg.turn = 1; $leg.revision = 2
        $leg.legal_moves = @(0)
        $leg.history = @(@{ color = 2; move = -1; participant = 1 })
    }
    if ($Phase -eq 'Finished') {
        $board[0] = 1; $board[1] = 1
        $leg.turn = $null; $leg.revision = 3; $leg.status = 'finished'; $leg.legal_moves = @()
        $leg.history += @{ color = 1; move = 0; participant = 0 }
        $leg.result_discs = if ($Loss) { @(3, 61) } else { @(64, 0) }
    }
    $match = @{
        id = $Id; bot_a = 1; bot_b = 2; status = $status
        state = @{
            version = 1; revision = $leg.revision
            status = if ($Phase -eq 'Finished') { 'finished' } else { 'active' }
            legs = @($leg)
        }
    }
    if ($Id -lt 0) {
        $match.round_no = 1
        $match.room_created_at = 1000
    }
    if ($Phase -eq 'Pending') {
        $match.bot_a = 2
        $match.bot_b = 1
    }
    if ($Phase -eq 'Finished') { $match.state.totals = $leg.result_discs }
    return $match
}

function Send-MockMatch($Mock, [long]$Id, [bool]$Loss, [string]$Phase) {
    Send-MockEvent $Mock @{ type = 'match'; view = 'agent'; match = (New-MockMatch $Id $Loss $Phase) }
}
