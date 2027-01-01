#requires -Version 7.0
# Builds the browser image and runs its tests inside a one-off container built from it, so they
# exercise the same Chromium + Bun combination the shipped image uses. The service
# folder is bind-mounted read-only; nothing is written back to it and no container is left
# running (`docker run --rm`). Needs no host Chromium install.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'browser-compose.ps1')

Invoke-BrowserCompose -Arguments @('build', 'browser')

$docker = Get-Command 'docker' -CommandType Application -ErrorAction Stop | Select-Object -First 1
$policyMount = '{0}:/config/policy.json:ro' -f (Join-Path $BrowserRoot '../configuration/services/browser/policy.json')
$sourceMount = "{0}:/opt/browser-src:ro" -f $BrowserRoot

& $docker.Source run --rm `
    --shm-size 1g `
    --entrypoint bun `
    --volume $sourceMount `
    --volume $policyMount `
    aistudio-browser:local `
    test /opt/browser-src/tests
if ($LASTEXITCODE -ne 0) { throw 'In-container browser service tests failed.' }
Write-Host 'In-container tests passed.'
