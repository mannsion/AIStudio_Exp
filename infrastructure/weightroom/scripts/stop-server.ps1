#requires -Version 7.0
# Stops the weightroom container. Jobs in progress resume on the next start.
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'weightroom-compose.ps1')
Invoke-WeightroomCompose -Arguments @('stop', 'weightroom')
