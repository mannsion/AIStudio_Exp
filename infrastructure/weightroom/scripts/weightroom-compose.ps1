#requires -Version 7.0
# Shared by the weightroom scripts: compose with configuration/local.env, and WEIGHTROOM_HOME resolved
# the same way the service resolves it (environment, then local.env, then the OS cache folder).

$WeightroomRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$WeightroomEnv = Join-Path $WeightroomRoot 'configuration/local.env'
if (-not (Test-Path -LiteralPath $WeightroomEnv)) {
    Copy-Item -LiteralPath (Join-Path $WeightroomRoot 'configuration/local.env.example') -Destination $WeightroomEnv
}

function Get-WeightroomEnvValue([string]$Name) {
    $line = Get-Content -LiteralPath $WeightroomEnv | Where-Object { $_ -match "^\s*$Name\s*=" } | Select-Object -First 1
    if ($line) { return ($line -split '=', 2)[1].Trim().Trim('"', "'") }
    return ''
}

function Resolve-WeightroomHome {
    if ($env:WEIGHTROOM_HOME) { return $env:WEIGHTROOM_HOME }
    $configured = Get-WeightroomEnvValue 'WEIGHTROOM_HOME'
    if ($configured) { return $configured }
    if ($IsWindows) { return Join-Path $env:LOCALAPPDATA 'AIStudio/cache/models' }
    if ($IsMacOS) { return Join-Path $HOME 'Library/Caches/AIStudio/models' }
    if ($env:XDG_CACHE_HOME -and $env:XDG_CACHE_HOME.StartsWith('/')) { return Join-Path $env:XDG_CACHE_HOME 'aistudio/models' }
    return Join-Path $HOME '.cache/aistudio/models'
}

function Invoke-WeightroomCompose {
    param([string[]]$Arguments, [switch]$Capture)
    $env:WEIGHTROOM_HOME = Resolve-WeightroomHome
    $null = New-Item -ItemType Directory -Force -Path $env:WEIGHTROOM_HOME
    $docker = Get-Command 'docker' -CommandType Application -ErrorAction Stop | Select-Object -First 1
    $all = @('compose', '--project-directory', $WeightroomRoot, '--env-file', $WeightroomEnv, '--file', (Join-Path $WeightroomRoot 'compose.yaml')) + $Arguments
    if ($Capture) { return & $docker.Source @all }
    & $docker.Source @all
    if ($LASTEXITCODE -ne 0) { throw "docker compose $($Arguments -join ' ') failed." }
}
