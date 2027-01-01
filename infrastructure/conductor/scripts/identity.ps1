#requires -Version 7.0
# Numeric identity metadata only. Never read service tokens or alter existing data ownership.
function Read-AIStudioIdentityValue {
    param([string]$File, [string]$Name)
    if (-not (Test-Path -LiteralPath $File)) { return '' }
    $line = Get-Content -LiteralPath $File | Where-Object { $_ -match ('^\s*' + [regex]::Escape($Name) + '\s*=') } | Select-Object -First 1
    if ($line) {
        $value = ($line -split '=', 2)[1].Trim()
        if ($value.Length -ge 2 -and $value.StartsWith("'") -and $value.EndsWith("'")) { return $value.Substring(1, $value.Length - 2).Replace("\'", "'") }
        return $value.Trim('"')
    }
    return ''
}

function Get-AIStudioDockerSocketGroup {
    param([Parameter(Mandatory)]$Configuration)
    $docker = Get-Command docker -CommandType Application -ErrorAction Stop | Select-Object -First 1
    $start = [Diagnostics.ProcessStartInfo]::new($docker.Source)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $probe = 'const { stat } = await import("node:fs/promises"); const socket = await stat("/socket"); if (socket.gid === null || (socket.mode & 61440) !== 49152) throw new Error("The configured Docker mount is not a Unix socket."); console.log(JSON.stringify({gid:socket.gid}));'
    foreach ($argument in @('run', '--rm', '--network', 'none', '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true', '--user', '65534:65534', '--mount', "type=bind,source=$($Configuration.docker.socket),target=/socket,readonly", $Configuration.docker.identityProbeImage, 'bun', '-e', $probe)) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $output = Receive-AIStudioProcessOutput -Process $process -Limit $Configuration.limits.launcherDiagnosticChars
        if ($process.ExitCode -ne 0 -or $output -notmatch '(?m)^\{"gid":(?<group>\d+)\}\s*$') { throw "Docker socket identity could not be verified. $output" }
        return $Matches.group
    } finally { $process.Dispose() }
}

function Initialize-AIStudioIdentity {
    $directory = Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/bootstrap'
    $file = Join-Path $directory 'local.env'
    $example = Join-Path $directory 'local.env.example'
    $values = @{}
    foreach ($entry in @(@('AISTUDIO_UID'), @('AISTUDIO_GID'))) {
        $value = [Environment]::GetEnvironmentVariable($entry[0], 'Process')
        if (-not $value) { $value = Read-AIStudioIdentityValue -File $file -Name $entry[0] }
        if (-not $value) { $value = Read-AIStudioIdentityValue -File $example -Name $entry[0] }
        $number = 0L
        if (-not [long]::TryParse($value, [ref]$number) -or $number -lt 0 -or $number -gt [uint32]::MaxValue -or ($entry[0] -eq 'AISTUDIO_UID' -and $number -eq 0)) { throw "Configure a valid non-root service identity in $file ($($entry[0]))." }
        $values[$entry[0]] = [string]$number
    }
    $actualGroup = Get-AIStudioDockerSocketGroup -Configuration (Get-AIStudioBootstrap)
    $configuredGroup = $env:AISTUDIO_DOCKER_GID
    if (-not $configuredGroup) { $configuredGroup = Read-AIStudioIdentityValue -File $file -Name 'AISTUDIO_DOCKER_GID' }
    if ($configuredGroup -and $configuredGroup -ne $actualGroup) { throw "AISTUDIO_DOCKER_GID does not match the Docker daemon socket. Set it to $actualGroup in $file, then retry." }
    $values.AISTUDIO_DOCKER_GID = $actualGroup
    foreach ($name in @('WEIGHTROOM_HOME', 'AISTUDIO_WEIGHTROOM_ENV', 'AISTUDIO_NATIVE_WEIGHTROOM_HOME', 'AISTUDIO_NATIVE_STACK_ROOT', 'AISTUDIO_WEIGHTROOM_HOME_SOURCE')) {
        $value = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($value) { $values[$name] = $value }
    }
    $content = Get-Content -LiteralPath $(if (Test-Path -LiteralPath $file) { $file } else { $example }) -Raw
    foreach ($name in $values.Keys) {
        [Environment]::SetEnvironmentVariable($name, $values[$name], 'Process')
        if ($name -notin @('AISTUDIO_UID', 'AISTUDIO_GID') -or -not (Test-Path -LiteralPath $file)) {
            $pattern = '(?m)^\s*' + $name + '\s*=.*$'
            $encoded = if ($name -notin @('AISTUDIO_UID', 'AISTUDIO_GID', 'AISTUDIO_DOCKER_GID')) { "'" + $values[$name].Replace("'", "\'") + "'" } else { $values[$name] }
            $line = "$name=$encoded"
            if ($content -match $pattern) { $content = [regex]::Replace($content, $pattern, [Text.RegularExpressions.MatchEvaluator]{ param($match) $line }) }
            else { $content += "`n$line`n" }
        }
    }
    if (-not (Test-Path -LiteralPath $file) -or $content -ne (Get-Content -LiteralPath $file -Raw)) { [IO.File]::WriteAllText($file, $content) }
}
