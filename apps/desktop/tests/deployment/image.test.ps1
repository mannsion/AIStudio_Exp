#requires -Version 7.0
[CmdletBinding()]
param([string]$Image = 'aistudio-app:astra-test')
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$name = 'aistudio-runtime-test-' + [guid]::NewGuid().ToString('N')
$created = $false
try {
    $result = & docker run --detach --name $name --user 1000:1000 --read-only --cap-drop ALL --security-opt no-new-privileges:true --network none --tmpfs /tmp --env AISTUDIO_DEFAULT_SETTINGS_DIR=/opt/aistudio/defaultSettings $Image 2>&1
    if ($LASTEXITCODE -ne 0) { throw "The isolated app runtime could not start: $result" }
    $created = $true
    $probe = 'const health=await fetch("http://127.0.0.1:3100/health",{signal:AbortSignal.timeout(2000)}); if(health.status!==200 || (await health.json()).ok!==true) throw new Error("Health route failed"); const page=await fetch("http://127.0.0.1:3100/",{signal:AbortSignal.timeout(2000)}); const html=await page.text(); if(page.status!==200 || !html.includes("AIStudio") || !html.includes("<html")) throw new Error("Server-rendered app failed"); console.log("Health and server-rendered app returned 200.");'
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds(30)
    do {
        $result = & docker exec $name bun -e $probe 2>&1
        if ($LASTEXITCODE -eq 0) { Write-Host $result; return }
        $running = & docker inspect --format '{{.State.Running}}' $name 2>&1
        if ($LASTEXITCODE -ne 0 -or $running -ne 'true') { break }
        Start-Sleep -Milliseconds 250
    } while ([DateTimeOffset]::UtcNow -lt $deadline)
    # This fixture has no repository/data mounts, credentials or outbound network.
    $diagnostics = & docker logs --tail 30 $name 2>&1
    throw "The non-root, read-only app runtime did not pass its HTTP checks: $result`n$diagnostics"
} finally {
    if ($created) { $null = & docker rm --force $name 2>&1 }
}
