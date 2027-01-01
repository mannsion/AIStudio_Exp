#requires -Version 7.0
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$fixture = Join-Path ([IO.Path]::GetTempPath()) ('aistudio-compose-' + [guid]::NewGuid())
try {
    $configuration = Join-Path $fixture 'infrastructure/configuration'
    $null = New-Item -ItemType Directory -Force -Path $configuration
    Copy-Item -LiteralPath (Join-Path $root 'compose.yaml') -Destination $fixture
    Copy-Item -LiteralPath (Join-Path $root 'infrastructure/configuration/stack.yaml') -Destination $configuration
    foreach ($service in Get-ChildItem -LiteralPath (Join-Path $root 'infrastructure/configuration/services') -Directory) {
        $target = Join-Path $configuration "services/$($service.Name)"
        $null = New-Item -ItemType Directory -Force -Path $target
        foreach ($name in @('compose.yaml', 'traefik.yaml', 'local.env.example')) {
            $source = Join-Path $service.FullName $name
            if (Test-Path -LiteralPath $source) { Copy-Item -LiteralPath $source -Destination $target }
        }
        foreach ($variant in Get-ChildItem -LiteralPath $service.FullName -Directory) {
            $source = Join-Path $variant.FullName 'compose.yaml'
            if (Test-Path -LiteralPath $source) {
                $destination = Join-Path $target $variant.Name
                $null = New-Item -ItemType Directory -Force -Path $destination
                Copy-Item -LiteralPath $source -Destination $destination
            }
        }
        $example = Join-Path $target 'local.env.example'
        if (Test-Path -LiteralPath $example) { Copy-Item -LiteralPath $example -Destination (Join-Path $target 'local.env') }
    }
    $vendor = Join-Path $fixture 'infrastructure/weightroom'
    $null = New-Item -ItemType Directory -Force -Path (Join-Path $vendor 'configuration'), (Join-Path $configuration 'bootstrap')
    Copy-Item -LiteralPath (Join-Path $root 'infrastructure/weightroom/compose.yaml') -Destination $vendor
    Copy-Item -LiteralPath (Join-Path $root 'infrastructure/weightroom/configuration/local.env.example') -Destination (Join-Path $vendor 'configuration')
    [IO.File]::WriteAllText((Join-Path $configuration 'bootstrap/local.env'), "AISTUDIO_UID=1201`nAISTUDIO_GID=1202`nAISTUDIO_DOCKER_GID=952`nWEIGHTROOM_HOME=/fixture-models`nAISTUDIO_WEIGHTROOM_ENV=./infrastructure/weightroom/configuration/local.env.example`n")
    $start = [Diagnostics.ProcessStartInfo]::new((Get-Command docker -CommandType Application | Select-Object -First 1).Source)
    $start.UseShellExecute = $false
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.WorkingDirectory = $fixture
    foreach ($name in @('AISTUDIO_UID', 'AISTUDIO_GID', 'AISTUDIO_DOCKER_GID', 'WEIGHTROOM_HOME', 'WEIGHTROOM_UID', 'WEIGHTROOM_GID', 'AISTUDIO_WEIGHTROOM_ENV', 'AISTUDIO_COMFYUI_BACKEND', 'COMPOSE_PROFILES', 'HF_TOKEN', 'CIVITAI_API_KEY')) { $null = $start.Environment.Remove($name) }
    $start.Environment['COMFY_GPU'] = 'GPU-11111111-1111-1111-1111-111111111111'
    foreach ($argument in @('compose', '--profile', '*', '--project-name', 'aistudio-fixture', '--file', (Join-Path $fixture 'compose.yaml'), 'config', '--format', 'json')) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $output = $process.StandardOutput.ReadToEndAsync()
        $errors = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        if ($process.ExitCode -ne 0) { throw $errors.GetAwaiter().GetResult() }
        $model = $output.GetAwaiter().GetResult() | ConvertFrom-Json -AsHashtable
        if ($model.name -ne 'aistudio-fixture') { throw 'Project-name override must remain effective.' }
        foreach ($id in @('app', 'conductor', 'browser')) { if ($model.services[$id].user -ne '1201:1202') { throw "Shared account missing for $id (resolved: $($model.services[$id].user); services: $($model.services.Keys -join ','))." } }
        if ($model.services.weightroom.init) { throw 'The vendor image already owns its init process.' }
        if ($model.services.weightroom.healthcheck.start_interval -ne '1s') { throw 'Weightroom must probe promptly while its gateway route is starting.' }
        $libraryHosts = $model.services.weightroom.environment.WEIGHTROOM_ALLOWED_HOSTS.Split(',')
        if ($libraryHosts -notcontains 'weightroom' -or $libraryHosts -notcontains 'traefik' -or $libraryHosts -contains '*') { throw 'Weightroom must admit its service and internal gateway hosts without a wildcard.' }
        if ($model.services.traefik.command -contains '--providers.docker.allowemptyservices=true') { throw 'Starting service routes must fall through to the app namespace guard (JSON 503), not an empty Traefik service (bare 500).' }
        if ($model.services.comfyui.command -contains '--default-device' -or $model.services.comfyui.command -contains '--cuda-device') { throw 'ComfyUI arguments must not overwrite the selected CUDA visibility.' }
        if ($model.services.comfyui.build.context -ne (Join-Path $fixture 'infrastructure/comfyui') -or $model.services.comfyui.build.dockerfile -ne 'container/cuda/Dockerfile') { throw 'ComfyUI CUDA must preserve its service-root build context and explicit Dockerfile path.' }
        if (($model.services.comfyui.volumes | Where-Object target -eq '/opt/comfyui/pip.ini').source -ne (Join-Path $configuration 'services/comfyui/pip.ini')) { throw 'Shared ComfyUI bind paths must keep their common configuration anchor.' }
        foreach ($id in @('comfyui')) {
            $service = $model.services[$id]
            if ($service.runtime -ne 'nvidia' -or $service.ContainsKey('gpus') -or $service.deploy.resources.reservations.devices.Count) { throw 'CUDA variants must use explicit NVIDIA runtime injection without static CDI DeviceRequests.' }
            if ($service.environment.NVIDIA_VISIBLE_DEVICES -notmatch '^GPU-' -or $service.environment.NVIDIA_VISIBLE_DEVICES -ne $service.environment.CUDA_VISIBLE_DEVICES) { throw 'CUDA runtime and CUDA process visibility must share the selected UUID.' }
        }
        if ($model.services.comfyui.image -ne 'aistudio-comfyui:local') { throw 'The layout change must preserve existing CUDA image tags.' }
        if (-not (Test-Path -LiteralPath (Join-Path $root 'infrastructure/comfyui/container/cuda/Dockerfile') -PathType Leaf)) { throw 'The declared CUDA Dockerfile must exist.' }
        $start.Environment['AISTUDIO_COMFYUI_BACKEND'] = 'rocm'
        $unsupported = [Diagnostics.Process]::Start($start)
        try {
            $unsupportedOutput = $unsupported.StandardOutput.ReadToEndAsync()
            $unsupportedErrors = $unsupported.StandardError.ReadToEndAsync()
            $unsupported.WaitForExit()
            $null = $unsupportedOutput.GetAwaiter().GetResult()
            $null = $unsupportedErrors.GetAwaiter().GetResult()
            if ($unsupported.ExitCode -eq 0) { throw 'An unavailable compute variant must not silently fall back to CUDA.' }
        } finally { $unsupported.Dispose(); $null = $start.Environment.Remove('AISTUDIO_COMFYUI_BACKEND') }
        if ($model.services.weightroom.user -ne '1000:1000') { throw 'Weightroom must retain its vendor-configured service identity.' }
        foreach ($name in @('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'CIVITAI_API_KEY', 'CIVITAI_TOKEN')) { if ($model.services.weightroom.environment[$name]) { throw 'Source credentials must not enter Docker container environment metadata.' } }
        if ($model.services.weightroom.command -notcontains '/opt/aistudio/adapters/weightroom/entrypoint.ts') { throw 'Managed Weightroom must use the private memory handoff entrypoint.' }
        if ($model.services.conductor.environment.AISTUDIO_NATIVE_WEIGHTROOM_HOME -ne '/fixture-models') { throw 'Conductor must preserve the native library anchor before its internal mount override.' }
        if ($model.services.conductor.group_add -notcontains '952') { throw 'Conductor must use the explicit socket group.' }
        foreach ($id in @('conductor', 'app')) { if ($model.services[$id].pull_policy -ne 'build') { throw "Plain Compose up must build current source for $id instead of reusing stale local images." } }
        if ($model.services.app.profiles -notcontains 'release') { throw 'The packaged app must require its release profile.' }
        foreach ($id in @('browser', 'weightroom', 'comfyui')) { if ($model.services[$id].profiles -notcontains 'managed') { throw "Managed service $id must not start implicitly." } }
        if ($model.services.conductor.depends_on.traefik.condition -ne 'service_healthy') { throw 'Conductor must wait for healthy Traefik.' }
        if ($model.services.app.ContainsKey('depends_on')) { throw 'The release app must render independently of foundation startup.' }
        foreach ($id in $model.services.Keys) { if ($id -ne 'traefik' -and $model.services[$id].ports.Count) { throw "Private service $id must not publish a port." } }
        if (($model.services.conductor.volumes | Where-Object target -eq '/model-store').source -ne '/fixture-models') { throw 'The shared machine profile must supply the model home to nested service includes.' }
        if ($model.services.app.environment.ContainsKey('WEIGHTROOM_HOME') -or ($model.services.app.volumes | Where-Object target -eq '/model-store')) { throw 'The app must use the library API broker rather than a fixed filesystem mount.' }
        $start.ArgumentList.RemoveAt(2)
        $start.ArgumentList.RemoveAt(1)
        $foundation = [Diagnostics.Process]::Start($start)
        try {
            $foundationOutput = $foundation.StandardOutput.ReadToEndAsync()
            $foundationErrors = $foundation.StandardError.ReadToEndAsync()
            $foundation.WaitForExit()
            if ($foundation.ExitCode -ne 0) { throw $foundationErrors.GetAwaiter().GetResult() }
            $default = $foundationOutput.GetAwaiter().GetResult() | ConvertFrom-Json -AsHashtable
            if (($default.services.Keys | Sort-Object) -join ',' -ne 'conductor,traefik') { throw 'Default Compose up must activate only the infrastructure foundation.' }
        } finally { $foundation.Dispose() }
        Write-Host 'Compose machine profile, project name, profiles and port isolation passed.'
    } finally { $process.Dispose() }
} finally { Remove-Item -LiteralPath $fixture -Recurse -Force }
