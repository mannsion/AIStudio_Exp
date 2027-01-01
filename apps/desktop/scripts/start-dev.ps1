#requires -Version 7.0
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$appRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $appRoot '../../infrastructure/conductor/scripts/bootstrap.ps1')
if ($env:DOCKER_HOST -and -not $env:DOCKER_CONTEXT) { $endpoint = $env:DOCKER_HOST }
else {
    $context = & docker context inspect --format '{{json .Endpoints.docker.Host}}'
    if ($LASTEXITCODE -ne 0) { throw 'The Docker context could not be inspected.' }
    $endpoint = $context | ConvertFrom-Json
}
if ($endpoint -notmatch '^(unix://|npipe://|tcp://(127\.0\.0\.1|localhost)(:|/))') { throw 'Local HMR requires a local Docker Engine or Docker Desktop context.' }
Clear-AIStudioDevelopmentRoute
Stop-AIStudioReleaseInterface
# Development serves exactly one build: the release app container must not answer while local Vite runs or restarts.
Invoke-AIStudioCompose -Arguments @('stop', 'app')
$config = Get-AIStudioBootstrap
$networkIds = @(& docker network ls --filter "label=com.docker.compose.project=$($config.docker.project)" --filter 'label=com.docker.compose.network=default' --format '{{.ID}}')
if ($LASTEXITCODE -ne 0 -or $networkIds.Count -ne 1) { throw 'The AIStudio gateway network is not available. Run bun run up from the project root, then retry bun run dev.' }
$operatingSystem = & docker info --format '{{.OperatingSystem}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker must be running for the development gateway.' }
$bind = '127.0.0.1'
if ($IsLinux -and $operatingSystem -notlike '*Docker Desktop*') {
    $network = & docker network inspect $networkIds[0] --format '{{json .IPAM.Config}}'
    if ($LASTEXITCODE -ne 0) { throw 'The project private Docker bridge could not be inspected.' }
    $bind = @($network | ConvertFrom-Json | Where-Object { $_.Gateway -and $_.Gateway -notmatch ':' })[0].Gateway
    $addresses = foreach ($interface in [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
        foreach ($unicast in $interface.GetIPProperties().UnicastAddresses) { $unicast.Address.ToString() }
    }
    if (-not $bind -or $bind -notin $addresses) { throw 'Docker did not report a bridge address on this host. Local HMR will not bind a public interface.' }
}
$env:AISTUDIO_DEV_BIND_HOST = $bind
$env:AISTUDIO_APP_PORT = [string]$config.app.port
$env:AISTUDIO_GATEWAY_URL = Get-AIStudioGatewayUrl
$env:AISTUDIO_DEV_SESSION = [guid]::NewGuid().ToString('N')
$env:AISTUDIO_DEV_PROJECT = $config.docker.project
$env:AISTUDIO_DEV_ROUTE_DIRECTORY = Join-Path $script:AIStudioStackRoot 'infrastructure/configuration/services/traefik/dynamic'
$route = Join-Path $env:AISTUDIO_DEV_ROUTE_DIRECTORY 'aistudio-development.yaml'
$lease = Join-Path $env:AISTUDIO_DEV_ROUTE_DIRECTORY 'aistudio-development.lease'
try {
    Push-Location $appRoot
    # The dev server's memory grows with every hot reload; at its heap limit V8 aborts it (seen after a long day of edits: every page then
    # answered 404 until someone ran the task again). A crash starts it again here, with the same route and session; Ctrl+C ends the
    # script before this line is reached, and a clean exit ends the loop.
    $restarts = 0
    while ($true) {
        & bunx vite
        $code = $LASTEXITCODE
        if ($code -eq 0) { break }
        # 130, 143, 137: someone stopped it (Ctrl+C, kill); anything else is a crash
        if ($code -in 130, 143, 137 -or $restarts -ge 20) { throw 'The local Vite development server stopped with an error.' }
        $restarts++
        Write-Host "The local Vite development server stopped (exit code $code); starting it again ($restarts of 20)."
    }
} finally {
    Pop-Location
    if ((Test-Path -LiteralPath $route) -and (Get-Content -LiteralPath $route -TotalCount 1) -eq "# AIStudio development $env:AISTUDIO_DEV_SESSION") {
        Remove-Item -LiteralPath $route
        if (Test-Path -LiteralPath $lease) { Remove-Item -LiteralPath $lease }
    }
}
