#Requires -Version 7.0

param(
    [string] $BlenderExecutable = 'blender'
)

$ErrorActionPreference = 'Stop'
$probe = Join-Path $PSScriptRoot 'verify_human_render.py'
$workDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("aistudio-human-render-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $workDirectory | Out-Null
$previousAudio = $env:ALSOFT_DRIVERS
try {
    $env:ALSOFT_DRIVERS = 'null'
    & $BlenderExecutable --background -noaudio --factory-startup --python-exit-code 1 --python $probe -- $workDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "Human render verification failed with exit code $LASTEXITCODE."
    }
}
finally {
    $env:ALSOFT_DRIVERS = $previousAudio
    Remove-Item -LiteralPath $workDirectory -Recurse -Force -ErrorAction SilentlyContinue
}
