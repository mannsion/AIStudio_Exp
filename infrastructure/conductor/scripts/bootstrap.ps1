#requires -Version 7.0
# Shared Docker-only foundation bootstrap. Service policy and dependency groups are data.
$script:AIStudioImplementationRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$script:AIStudioStackRoot = if ($env:AISTUDIO_STACK_ROOT) { [IO.Path]::GetFullPath($env:AISTUDIO_STACK_ROOT) } else { $script:AIStudioImplementationRoot }
. (Join-Path $PSScriptRoot 'identity.ps1')

function Get-AIStudioBootstrap {
    $path = Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/bootstrap/startup.json'
    $config = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json -AsHashtable
    if ($config.version -ne 1 -or -not $config.groups.bootstrap.Count -or -not $config.groups.development.Count) { throw 'The startup service catalog is invalid.' }
    foreach ($group in $config.groups.Values) {
        foreach ($id in $group) {
            if ($id -notmatch '^[a-z][a-z0-9-]*$' -or $id -notin $config.services.id) { throw 'A startup group names an invalid service.' }
        }
    }
    return $config
}

function Initialize-AIStudioConfiguration {
    foreach ($example in Get-ChildItem -Path (Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/services/*/local.env.example') -File) {
        $target = Join-Path $example.DirectoryName 'local.env'
        if (-not (Test-Path -LiteralPath $target)) { Copy-Item -LiteralPath $example.FullName -Destination $target }
    }
    $weightroomLocal = './infrastructure/weightroom/configuration/local.env'
    $env:AISTUDIO_WEIGHTROOM_ENV = if (Test-Path -LiteralPath (Join-Path $script:AIStudioStackRoot $weightroomLocal)) { $weightroomLocal } else { "$weightroomLocal.example" }
    if (-not $env:WEIGHTROOM_HOME) {
        $machine = Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/bootstrap/local.env'
        $env:WEIGHTROOM_HOME = Read-AIStudioIdentityValue -File $machine -Name 'WEIGHTROOM_HOME'
        $env:AISTUDIO_WEIGHTROOM_HOME_SOURCE = Read-AIStudioIdentityValue -File $machine -Name 'AISTUDIO_WEIGHTROOM_HOME_SOURCE'
    }
    $access = [uri]::new((Join-Path $script:AIStudioImplementationRoot 'infrastructure/weightroom/packages/server/src/access.ts')).AbsoluteUri
    $source = 'const { readFileSync } = await import("node:fs"); const { homeFromLocalEnv, resolveHome } = await import(process.argv[1]); const text = readFileSync(process.argv[2], "utf8"); const override=process.env.WEIGHTROOM_HOME || homeFromLocalEnv(text); const prior=process.env.AISTUDIO_WEIGHTROOM_HOME_SOURCE; const os=process.platform==="win32"?"windows":process.platform; console.log(JSON.stringify({home:resolveHome({override,env:process.env,os}),source:override?(prior==="cache"?"cache":"configured"):"cache"}));'
    $resolved = & bun -e $source $access (Join-Path $script:AIStudioStackRoot $env:AISTUDIO_WEIGHTROOM_ENV)
    if ($LASTEXITCODE -ne 0 -or -not $resolved) { throw 'Weightroom library location could not be resolved.' }
    $resolution = $resolved | ConvertFrom-Json
    $env:WEIGHTROOM_HOME = [string]$resolution.home
    $env:AISTUDIO_NATIVE_WEIGHTROOM_HOME = $env:WEIGHTROOM_HOME
    $env:AISTUDIO_NATIVE_STACK_ROOT = $script:AIStudioStackRoot
    $env:AISTUDIO_WEIGHTROOM_HOME_SOURCE = [string]$resolution.source
    $null = New-Item -ItemType Directory -Force -Path $env:WEIGHTROOM_HOME
    Initialize-AIStudioIdentity
}

function Get-AIStudioGatewayUrl {
    $config = Get-AIStudioBootstrap
    $port = $config.gateway.port
    $file = Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/services/traefik/local.env'
    if (Test-Path -LiteralPath $file) {
        $line = Get-Content -LiteralPath $file | Where-Object { $_ -match '^\s*AISTUDIO_PORT\s*=' } | Select-Object -First 1
        if ($line) { $port = ($line -split '=', 2)[1].Trim().Trim('"', "'") }
    }
    if ($env:AISTUDIO_PORT) { $port = $env:AISTUDIO_PORT }
    $number = 0
    if (-not [int]::TryParse([string]$port, [ref]$number) -or $number -lt 1 -or $number -gt 65535) { throw 'The gateway port is invalid.' }
    return "http://$($config.gateway.publicHost):$number/"
}

function Protect-AIStudioDiagnostic {
    param([Parameter(Mandatory)][AllowEmptyString()][string]$Text)
    $text = $Text -replace '\x1B\[[0-?]*[ -/]*[@-~]', ''
    if ($text -match '(?i)\b(authorization|cookie|password|passwd|secret|token|api[_-]?key|credential)\b["'']?\s*[:=]') { return '[Credential-bearing diagnostic omitted.]' }
    $text = $text -replace '(?i)(https?://)[^/\s@]+@', '$1[redacted]@'
    $text = $text -replace '(https?://[^\s?]+)\?[^\s]+', '$1?[redacted]'
    $text = $text -replace '(?i)\bBearer\s+[^\s"'']+', 'Bearer [redacted]'
    $text = $text -replace '\b([A-Z][A-Z0-9_]*=)(?:"[^"]*"|''[^'']*''|[^\s]+)', '$1[redacted]'
    return $text
}

function Receive-AIStudioProcessOutput {
    param([Parameter(Mandatory)][Diagnostics.Process]$Process, [Parameter(Mandatory)][int]$Limit)
    $tail = [Text.StringBuilder]::new()
    $append = {
        param([string]$Line)
        $line = Protect-AIStudioDiagnostic -Text $Line
        $null = $tail.AppendLine($line)
        if ($tail.Length -gt $Limit) { $null = $tail.Remove(0, $tail.Length - $Limit) }
        # Emit status labels only; build commands and their output stay in the bounded diagnostic tail.
        if ($line -match '^#(?<step>\d+)\s+(?<state>DONE|CACHED|ERROR)\b') {
            Write-Host "Docker build step $($Matches.step): $($Matches.state.ToLowerInvariant())."
        } elseif ($line -match '^\s*(Container|Network|Image)\s+[a-zA-Z0-9_.:/-]+\s+(Creating|Created|Recreate|Recreated|Starting|Started|Running|Waiting|Healthy|Error|Exited|Built|Pulling|Pulled)\s*$') {
            Write-Host $line.Trim()
        }
    }
    $streams = @($Process.StandardOutput, $Process.StandardError) | ForEach-Object {
        $buffer = [char[]]::new([Math]::Min($Limit, 4096))
        @{ Reader = $_; Buffer = $buffer; Task = $_.ReadAsync($buffer, 0, $buffer.Length); Line = [Text.StringBuilder]::new(); Omitted = $false }
    }
    while ($streams.Where({ $null -ne $_.Task }).Count) {
        $active = @($streams.Where({ $null -ne $_.Task }).Task)
        $null = [Threading.Tasks.Task]::WaitAny([Threading.Tasks.Task[]]$active)
        foreach ($stream in $streams) {
            if ($null -eq $stream.Task -or -not $stream.Task.IsCompleted) { continue }
            $count = $stream.Task.GetAwaiter().GetResult()
            if ($count -eq 0) {
                if ($stream.Omitted) { & $append '[Oversized diagnostic line omitted.]' }
                elseif ($stream.Line.Length) { & $append $stream.Line.ToString() }
                $stream.Task = $null
                continue
            }
            $chunk = [string]::new($stream.Buffer, 0, $count)
            $offset = 0
            while ($offset -lt $chunk.Length) {
                $newline = $chunk.IndexOf("`n", $offset)
                $end = if ($newline -lt 0) { $chunk.Length } else { $newline }
                $length = $end - $offset
                if ($stream.Line.Length + $length -gt $Limit) { $stream.Omitted = $true; $null = $stream.Line.Clear() }
                if (-not $stream.Omitted) { $null = $stream.Line.Append($chunk, $offset, $length) }
                if ($newline -ge 0) {
                    if ($stream.Omitted) { & $append '[Oversized diagnostic line omitted.]' }
                    else { & $append $stream.Line.ToString().TrimEnd("`r") }
                    $null = $stream.Line.Clear()
                    $stream.Omitted = $false
                }
                $offset = $end + 1
            }
            $stream.Task = $stream.Reader.ReadAsync($stream.Buffer, 0, $stream.Buffer.Length)
        }
    }
    $Process.WaitForExit()
    return $tail.ToString().Trim()
}

function Invoke-AIStudioCompose {
    param([Parameter(Mandatory)][string[]]$Arguments)
    $docker = Get-Command 'docker' -CommandType Application -ErrorAction Stop | Select-Object -First 1
    $start = [Diagnostics.ProcessStartInfo]::new($docker.Source)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.WorkingDirectory = $script:AIStudioStackRoot
    foreach ($argument in (@('compose', '--ansi', 'never', '--progress', 'plain', '--project-name', (Get-AIStudioBootstrap).docker.project, '--project-directory', $script:AIStudioStackRoot, '--file', (Join-Path $script:AIStudioStackRoot 'compose.yaml')) + $Arguments)) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $diagnostics = Receive-AIStudioProcessOutput -Process $process -Limit (Get-AIStudioBootstrap).limits.launcherDiagnosticChars
        if ($process.ExitCode -ne 0) {
            $details = if ($diagnostics) { "`n$diagnostics" } else { ' Docker returned no diagnostic output.' }
            throw "Docker could not prepare the AIStudio stack (exit $($process.ExitCode)).$details"
        }
    }
    finally { $process.Dispose() }
}

function Start-AIStudioBootstrap {
    param([switch]$Rebuild, [switch]$Development)
    Initialize-AIStudioConfiguration
    if (-not $Development) { Clear-AIStudioDevelopmentRoute }
    $config = Get-AIStudioBootstrap
    $services = if ($Development) { $config.groups.development } else { $config.groups.bootstrap }
    $waitSeconds = [string][Math]::Ceiling($config.timings.commandTimeoutMs / 1000)
    Write-Host $(if ($Development) { 'Preparing the infrastructure foundation...' } else { 'Preparing the release foundation and AIStudio interface...' })
    # Compose owns foundation health ordering. Build every selected local image, including Conductor.
    $arguments = @('up', '--detach', '--build', '--wait', '--wait-timeout', $waitSeconds) + $(if ($Rebuild) { @('--force-recreate') } else { @() }) + @($services)
    Invoke-AIStudioCompose -Arguments $arguments
    return Get-AIStudioGatewayUrl
}

function Stop-AIStudioReleaseInterface {
    # Development serves exactly one build. The release-only bootstrap services (the app container) are stopped so the
    # gateway can never fall back to an older build while local Vite starts, restarts or after it stops; release restarts them.
    Initialize-AIStudioConfiguration
    $config = Get-AIStudioBootstrap
    $release = @($config.groups.bootstrap | Where-Object { $_ -notin $config.groups.development })
    if ($release.Count) { Invoke-AIStudioCompose -Arguments (@('--profile', '*', 'stop') + $release) }
}

function Clear-AIStudioDevelopmentRoute {
    $directory = Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/services/traefik/dynamic'
    $route = Join-Path $directory 'aistudio-development.yaml'
    $lease = Join-Path $directory 'aistudio-development.lease'
    if (-not (Test-Path -LiteralPath $route)) { return }
    if ((Get-Content -LiteralPath $route -TotalCount 1) -notmatch '^# AIStudio development (?<owner>[a-zA-Z0-9-]+)$') { throw 'The generated development route has an unrecognized owner. Review it before starting a release.' }
    $owner = $Matches.owner
    if (Test-Path -LiteralPath $lease) {
        $claim = Get-Content -LiteralPath $lease -Raw | ConvertFrom-Json
        if ($claim.owner -eq $owner) {
            $running = Get-Process -Id $claim.pid -ErrorAction SilentlyContinue
            if ($running -and [Math]::Abs(([DateTimeOffset]$running.StartTime).ToUnixTimeMilliseconds() - $claim.startedAt) -lt 5000) { throw 'Another local Vite development server (bun run dev or bun run desktop) is running. Stop it first.' }
        }
    }
    Remove-Item -LiteralPath $route
    if (Test-Path -LiteralPath $lease) { Remove-Item -LiteralPath $lease }
}

function Wait-AIStudioInterface {
    param([Parameter(Mandatory)][string]$Gateway)
    $config = Get-AIStudioBootstrap
    $deadline = [DateTimeOffset]::UtcNow.AddMilliseconds($config.timings.commandTimeoutMs)
    while ([DateTimeOffset]::UtcNow -lt $deadline) {
        try {
            $state = Invoke-RestMethod -Uri ($Gateway.TrimEnd('/') + '/health') -TimeoutSec ([Math]::Max(1, [Math]::Ceiling($config.timings.healthTimeoutMs / 1000)))
            if ($state.ok -eq $true) { return }
        } catch { }
        Start-Sleep -Milliseconds $config.timings.pollMs
    }
    throw 'The AIStudio interface did not become ready. Check the bootstrap containers in Docker.'
}
