#requires -Version 7.0
# Builds and starts the weightroom container and waits until it answers.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'weightroom-compose.ps1')

if (-not $env:HF_TOKEN) { Write-Host 'Note: HF_TOKEN is not set; gated or private Hugging Face models will fail.' }
if (-not $env:CIVITAI_API_KEY) { Write-Host 'Note: CIVITAI_API_KEY is not set; Civitai downloads that need an account will fail.' }

Invoke-WeightroomCompose -Arguments @('up', '--detach', '--build', 'weightroom')
$port = Get-WeightroomEnvValue 'WEIGHTROOM_PORT'
if (-not $port) { $port = '8793' }

for ($attempt = 0; $attempt -lt 120; $attempt++) {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/health" -TimeoutSec 2
        Write-Host "weightroom: http://127.0.0.1:$port  ($($health.models) models · home $env:WEIGHTROOM_HOME)"
        Write-Host "Open the UI with the link from: bun run cli ui --home `"$env:WEIGHTROOM_HOME`""
        return
    }
    catch { Start-Sleep -Milliseconds 500 }
}
throw 'weightroom did not answer. Check: docker compose logs weightroom'
