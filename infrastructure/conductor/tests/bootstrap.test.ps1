#requires -Version 7.0
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '../scripts/bootstrap.ps1')

function Assert-Bootstrap {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

foreach ($sample in @('Authorization: Bearer fixture-private', '{"apiKey":"fixture-private"}', 'token=fixture-private', 'PASSWORD=fixture-private', 'failed https://user:fixture-private@example.test/models?key=fixture-query')) {
    $safe = Protect-AIStudioDiagnostic -Text $sample
    Assert-Bootstrap (-not $safe.Contains('fixture-private') -and -not $safe.Contains('fixture-query')) 'Credential details must not reach bootstrap diagnostics.'
}
Assert-Bootstrap ((Protect-AIStudioDiagnostic -Text 'src/main.ts(4): error TS2307: Cannot find module.') -match 'TS2307') 'Compiler diagnostics must remain actionable.'

$access = [uri]::new((Join-Path $script:AIStudioStackRoot 'infrastructure/weightroom/packages/server/src/access.ts')).AbsoluteUri
$source = 'const { readFileSync } = await import("node:fs"); const {homeFromLocalEnv,resolveHome}=await import(process.argv[1]); const os=process.platform==="win32"?"windows":process.platform; const home=resolveHome({override:homeFromLocalEnv(readFileSync(process.argv[2],"utf8")),env:process.env,os}); if(!home) throw new Error("No home"); console.log("resolved");'
$resolved = & bun -e $source $access (Join-Path $script:AIStudioStackRoot 'infrastructure/weightroom/configuration/local.env.example')
Assert-Bootstrap ($LASTEXITCODE -eq 0 -and $resolved -eq 'resolved') 'Weightroom location must resolve through its read-only shared implementation.'

$info = [Diagnostics.ProcessStartInfo]::new((Get-Process -Id $PID).Path)
$info.UseShellExecute = $false
$info.RedirectStandardOutput = $true
$info.RedirectStandardError = $true
foreach ($argument in @('-NoLogo', '-NoProfile', '-Command', '[Console]::Out.WriteLine("x" * 4096); [Console]::Error.WriteLine("API_KEY=fixture-private"); [Console]::Error.WriteLine("src/main.ts: error TS2307: Cannot find module."); exit 7')) { $info.ArgumentList.Add($argument) }
$process = [Diagnostics.Process]::Start($info)
try {
    $diagnostics = Receive-AIStudioProcessOutput -Process $process -Limit 512
    Assert-Bootstrap ($diagnostics.Length -le 512) 'Captured output must stay bounded.'
    Assert-Bootstrap (-not $diagnostics.Contains('fixture-private')) 'Captured errors must be sanitized.'
    Assert-Bootstrap ($diagnostics.Contains('TS2307') -and $process.ExitCode -eq 7) 'Both diagnostic streams must drain without losing the failure.'
} finally { $process.Dispose() }

$script:composeCalls = [Collections.Generic.List[object]]::new()
$script:routeChecks = 0
function Initialize-AIStudioConfiguration { }
function Clear-AIStudioDevelopmentRoute { $script:routeChecks++ }
function Get-AIStudioBootstrap { return @{ timings = @{ commandTimeoutMs = 30000 }; groups = @{ bootstrap = @('gateway-fixture', 'vault-fixture', 'controller-fixture', 'interface-fixture'); development = @('gateway-fixture', 'vault-fixture', 'controller-fixture') } } }
function Invoke-AIStudioCompose { param([string[]]$Arguments); $script:composeCalls.Add($Arguments) }
function Get-AIStudioGatewayUrl { return 'http://127.0.0.1:3000/' }
$null = Start-AIStudioBootstrap
$null = Start-AIStudioBootstrap -Rebuild
$null = Start-AIStudioBootstrap -Development
Assert-Bootstrap (($script:composeCalls[0] -join ' ') -eq 'up --detach --build --wait --wait-timeout 30 gateway-fixture vault-fixture controller-fixture interface-fixture') 'Release startup must build the current vault and app, honor dependencies and wait for health with a configured bound.'
Assert-Bootstrap ($script:composeCalls[1] -contains '--force-recreate') 'An explicit rebuild must recreate the foundation.'
Assert-Bootstrap (-not ($script:composeCalls[1] -contains '--no-cache')) 'An explicit rebuild must preserve the build cache.'
Assert-Bootstrap (($script:composeCalls[2] -join ' ') -eq 'up --detach --build --wait --wait-timeout 30 gateway-fixture vault-fixture controller-fixture') 'Development must prepare the current ordered vault foundation without building the packaged app.'
Assert-Bootstrap ($script:routeChecks -eq 2) 'Infrastructure-only refresh must not remove a live Vite route.'
foreach ($call in $script:composeCalls) { Assert-Bootstrap ($call -notcontains '--no-deps' -and $call -notcontains '--no-recreate') 'Foundation launch must preserve Compose dependency ordering and reconciliation.' }
function Invoke-AIStudioCompose { param([string[]]$Arguments); throw 'Fixture dependency health failure.' }
$failed = $false
try { Start-AIStudioBootstrap -Development > $null } catch { $failed = $_.Exception.Message.Contains('Fixture dependency health failure') }
Assert-Bootstrap $failed 'A failed foundation dependency must stop startup rather than continue to the application.'
Write-Host 'Bootstrap launcher regressions passed.'
