#requires -Version 7.0
# Starts only the Docker foundation, then opens the one Traefik URL. Other services start through Conductor setup.
[CmdletBinding()]
param(
    [ValidateSet('desktop', 'browser')][string]$Mode = 'browser',
    [switch]$ServicesOnly,
    [switch]$Rebuild,
    # Open the native client on the gateway and run local Vite (HMR) instead of the release foundation.
    [switch]$Development
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$appRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$bootstrapScript = Join-Path $appRoot '../../infrastructure/conductor/scripts/bootstrap.ps1'
. $bootstrapScript
$gateway = Get-AIStudioGatewayUrl
$browserMonitor = $null

if ($Development) { Stop-AIStudioReleaseInterface }

$executable = $null
# Desktop mode opens the local gateway in the default browser.
if ($Mode -eq 'desktop') { $Mode = 'browser' }

# The web app starts first; the window opens as soon as it answers, directly on the web app.
$window = [hashtable]::Synchronized(@{ process = $null })
$opener = if ($executable) {
    Start-ThreadJob -ArgumentList $bootstrapScript, $gateway, $executable, $appRoot, $window -ScriptBlock {
        param($BootstrapScript, $Gateway, $Executable, $AppRoot, $Window)
        $ErrorActionPreference = 'Stop'
        . $BootstrapScript
        Wait-AIStudioInterface -Gateway $Gateway
        $start = [Diagnostics.ProcessStartInfo]::new($Executable)
        $start.UseShellExecute = $false
        $start.WorkingDirectory = $AppRoot
        $start.ArgumentList.Add($Gateway)
        $Window.process = [Diagnostics.Process]::Start($start)
    }
} else { $null }
function Close-AIStudioWindow {
    if ($opener -and $opener.State -notin @('Completed', 'Failed', 'Stopped')) { Stop-Job -Job $opener }
    if ($opener) { Remove-Job -Job $opener -Force }
    if ($window.process -and -not $window.process.HasExited) { $window.process.Kill($true) }
}

if ($Development) {
    try { & (Join-Path $PSScriptRoot 'start-dev.ps1') }
    finally { Close-AIStudioWindow }
    return
}

try {
    if (-not $ServicesOnly -and $Mode -eq 'browser') {
        $browserMonitor = Start-Job -ArgumentList $bootstrapScript, $gateway -ScriptBlock {
            param($BootstrapScript, $Gateway)
            $ErrorActionPreference = 'Stop'
            . $BootstrapScript
            Wait-AIStudioInterface -Gateway $Gateway
            try {
                $open = [Diagnostics.ProcessStartInfo]::new($Gateway)
                $open.UseShellExecute = $true
                $browser = [Diagnostics.Process]::Start($open)
                if ($browser) { $browser.Dispose() }
            } catch {
                throw "AIStudio is ready, but the system browser could not be opened. Open $Gateway manually. $($_.Exception.Message)"
            }
        }
    }
    $null = Start-AIStudioBootstrap -Rebuild:$Rebuild
    if ($ServicesOnly) { Write-Host "AIStudio foundation started: $gateway"; return }
    if ($browserMonitor) {
        $null = Wait-Job -Job $browserMonitor
        $null = Receive-Job -Job $browserMonitor -ErrorAction Stop
    }
    if ($opener) { $null = Wait-Job -Job $opener; $null = Receive-Job -Job $opener -ErrorAction Stop }
    Write-Host "AIStudio: $gateway"
}
catch {
    Close-AIStudioWindow
    throw
}
finally {
    if ($browserMonitor) {
        if ($browserMonitor.State -notin @('Completed', 'Failed', 'Stopped')) { Stop-Job -Job $browserMonitor }
        Remove-Job -Job $browserMonitor -Force
    }
}
