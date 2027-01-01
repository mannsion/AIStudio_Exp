#requires -Version 7.0
# Shared by the browser scripts: Compose for the browser service with its local.env.

$BrowserRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$BrowserConfig = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../configuration/services/browser'))
$BrowserEnv = Join-Path $BrowserConfig 'local.env'
if (-not (Test-Path -LiteralPath $BrowserEnv)) {
    Copy-Item -LiteralPath (Join-Path $BrowserConfig 'local.env.example') -Destination $BrowserEnv
}

function Invoke-BrowserCompose {
    param([string[]]$Arguments, [switch]$Capture)

    $docker = Get-Command 'docker' -CommandType Application -ErrorAction Stop | Select-Object -First 1
    $all = @('compose', '--project-name', 'aistudio', '--project-directory', $BrowserConfig, '--env-file', $BrowserEnv, '--file', (Join-Path $BrowserConfig 'compose.yaml')) + $Arguments
    if ($Capture) { return & $docker.Source @all }
    & $docker.Source @all
    if ($LASTEXITCODE -ne 0) { throw "docker compose $($Arguments -join ' ') failed." }
}
