#requires -Version 7.0
# For hosts that drive weightroom from PowerShell (e.g. a repository that ensures its model manifest):
# runs this checkout's CLI with the given arguments. Dot-source it; it only defines a function.
#   Invoke-WeightroomCli -Arguments @('ensure', $manifest, '--server', $url)
#   $result = Invoke-WeightroomCli -Arguments @('ensure', $manifest, '--dry-run') -Json

$script:WeightroomCliRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))

function Invoke-WeightroomCli {
    param([Parameter(Mandatory)][string[]]$Arguments, [switch]$Json)

    $bun = Get-Command 'bun' -CommandType Application -ErrorAction Stop | Select-Object -First 1
    # bun run executes from this checkout so its workspace package.json applies; paths in $Arguments must be absolute
    $all = @('run', '--silent', '--cwd', $script:WeightroomCliRoot, 'cli') + $Arguments
    if ($Json) {
        $output = @(& $bun.Source @all '--json')
        if ($LASTEXITCODE -ne 0) { throw "weightroom $($Arguments[0]) failed (exit code $LASTEXITCODE)." }
        return ($output -join [Environment]::NewLine) | ConvertFrom-Json -AsHashtable
    }
    & $bun.Source @all
    if ($LASTEXITCODE -ne 0) { throw "weightroom $($Arguments[0]) failed (exit code $LASTEXITCODE)." }
}
