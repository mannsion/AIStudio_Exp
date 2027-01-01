#requires -Version 7.0
[CmdletBinding()]
param([string]$Image = 'weightroom:local')
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

# Only fixture containers are addressed. The source image is inspected, never pulled or rebuilt.
$name = 'aistudio-weightroom-handoff-test-' + [guid]::NewGuid().ToString('N')
$contextName = $env:DOCKER_CONTEXT
$endpoint = $env:DOCKER_HOST
if ($contextName -or -not $endpoint) {
    $arguments = @('context', 'inspect')
    if ($contextName) { $arguments += $contextName }
    $arguments += @('--format', '{{.Endpoints.docker.Host}}')
    $endpoint = & docker @arguments 2>&1
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve the current Docker context for the isolated handoff test.' }
    $endpoint = "$endpoint".Trim()
}
if ($endpoint -notmatch '^(unix|npipe)://') { throw 'The isolated handoff test requires a local Docker Engine or Docker Desktop context (Unix socket or Windows named pipe).' }
$null = & docker image inspect --format '{{.Id}}' $Image 2>&1
if ($LASTEXITCODE -ne 0) { throw "The vendor image '$Image' is not available locally. Build the configured Weightroom image before running this integration test." }

$directory = Split-Path -Parent $PSScriptRoot
try {
    Push-Location $directory
    try {
        & bun run tests/fixtures/weightroom-handoff/driver.ts $endpoint $Image $name
        if ($LASTEXITCODE -ne 0) { throw 'The real Docker Weightroom handoff regression failed; fixture cleanup is being completed.' }
    } finally { Pop-Location }
} finally {
    # Also clean up if the Bun driver was interrupted before its own finally completed.
    $null = & docker rm --force $name 2>&1
}
