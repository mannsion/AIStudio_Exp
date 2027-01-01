#requires -Version 7.0
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '../scripts/bootstrap.ps1')
$originalRoot = $script:AIStudioStackRoot
$names = @('AISTUDIO_UID', 'AISTUDIO_GID', 'AISTUDIO_DOCKER_GID', 'WEIGHTROOM_HOME', 'AISTUDIO_WEIGHTROOM_ENV')
$environment = @{}
foreach ($name in $names) { $environment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process'); [Environment]::SetEnvironmentVariable($name, $null, 'Process') }
$fixture = Join-Path ([IO.Path]::GetTempPath()) ('aistudio-identity-' + [guid]::NewGuid())
function Get-AIStudioDockerSocketGroup { return '952' }
try {
    $script:AIStudioStackRoot = $fixture
    $bootstrap = Join-Path $fixture 'infrastructure/configuration/bootstrap'
    $vault = Join-Path $fixture 'infrastructure/configuration/services/vault'
    $null = New-Item -ItemType Directory -Force -Path $bootstrap, $vault
    Copy-Item -LiteralPath (Join-Path $originalRoot 'infrastructure/configuration/bootstrap/startup.json') -Destination $bootstrap
    Copy-Item -LiteralPath (Join-Path $originalRoot 'infrastructure/configuration/bootstrap/local.env.example') -Destination $bootstrap
    [IO.File]::WriteAllText((Join-Path $vault 'local.env'), "VAULT_UID=1001`nVAULT_GID=1002`n")
    $env:WEIGHTROOM_HOME = "/fixture/model's library"
    $env:AISTUDIO_WEIGHTROOM_ENV = './infrastructure/weightroom/configuration/local.env.example'
    Initialize-AIStudioIdentity
    $machine = Join-Path $bootstrap 'local.env'
    if ((Read-AIStudioIdentityValue $machine 'AISTUDIO_UID') -ne '1001' -or (Read-AIStudioIdentityValue $machine 'AISTUDIO_GID') -ne '1002' -or (Read-AIStudioIdentityValue $machine 'AISTUDIO_DOCKER_GID') -ne '952') { throw 'First initialization must preserve the existing vault account and persist the discovered socket group.' }
    if ((Read-AIStudioIdentityValue $machine 'WEIGHTROOM_HOME') -ne $env:WEIGHTROOM_HOME) { throw 'The public model home must survive quoted env serialization.' }
    $before = [IO.File]::ReadAllText($machine)
    Initialize-AIStudioIdentity
    if ([IO.File]::ReadAllText($machine) -ne $before) { throw 'Repeated initialization must preserve the machine configuration.' }
    $env:AISTUDIO_DOCKER_GID = '123'
    $failed = $false
    try { Initialize-AIStudioIdentity } catch { $failed = $_.Exception.Message.Contains('does not match') }
    if (-not $failed) { throw 'A mismatched socket group must require an explicit configuration correction.' }
    $env:AISTUDIO_DOCKER_GID = '952'
    $env:AISTUDIO_UID = '0'
    $failed = $false
    try { Initialize-AIStudioIdentity } catch { $failed = $_.Exception.Message.Contains('non-root') }
    if (-not $failed) { throw 'Root must not be selected as the shared service identity.' }
    $routes = Join-Path $fixture 'infrastructure/configuration/services/traefik/dynamic'
    $null = New-Item -ItemType Directory -Force -Path $routes
    $route = Join-Path $routes 'aistudio-development.yaml'
    $lease = Join-Path $routes 'aistudio-development.lease'
    [IO.File]::WriteAllText($route, '# AIStudio development fixture-owner')
    [IO.File]::WriteAllText($lease, (@{ owner = 'fixture-owner'; pid = $PID; startedAt = ([DateTimeOffset](Get-Process -Id $PID).StartTime).ToUnixTimeMilliseconds() } | ConvertTo-Json))
    $failed = $false
    try { Clear-AIStudioDevelopmentRoute } catch { $failed = $_.Exception.Message.Contains('development is running') }
    if (-not $failed -or -not (Test-Path -LiteralPath $route)) { throw 'Release startup must preserve a live development owner.' }
    [IO.File]::WriteAllText($lease, '{"owner":"fixture-owner","pid":2147483647,"startedAt":1}')
    Clear-AIStudioDevelopmentRoute
    if ((Test-Path -LiteralPath $route) -or (Test-Path -LiteralPath $lease)) { throw 'Release startup must remove a stale development route after an interrupted owner.' }
    Write-Host 'Container identity regressions passed.'
} finally {
    $script:AIStudioStackRoot = $originalRoot
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process') }
    Remove-Item -LiteralPath $fixture -Recurse -Force
}
