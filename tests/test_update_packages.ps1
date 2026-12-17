$ErrorActionPreference = 'Stop'
$global:stopped = @()
$global:commands = @()
$global:started = @()
$global:messages = @()
$global:LASTEXITCODE = 0

function Get-CimInstance {
    @(
        [pscustomobject]@{ ProcessId = 10; ParentProcessId = 1; Name = 'uv.exe'; CommandLine = 'uv run simstack_runner --resource local --pull false' }
        [pscustomobject]@{ ProcessId = 11; ParentProcessId = 10; Name = 'simstack_runner.exe'; CommandLine = '"C:\tools\simstack_runner.exe" --resource local --pull false' }
        [pscustomobject]@{ ProcessId = 12; ParentProcessId = 11; Name = 'python.exe'; CommandLine = '"C:\Python\python.exe" "C:\tools\simstack_runner.exe" --resource local' }
        [pscustomobject]@{ ProcessId = 13; ParentProcessId = 10; Name = 'python.exe'; CommandLine = 'python.exe -c "print(simstack_runner)" --resource local' }
        [pscustomobject]@{ ProcessId = 60; ParentProcessId = 1; Name = 'uv.exe'; CommandLine = 'uv run simstack_runner --resource local' }
        [pscustomobject]@{ ProcessId = 61; ParentProcessId = 60; Name = 'python.exe'; CommandLine = 'python.exe -m simstack_runner --resource local' }
        [pscustomobject]@{ ProcessId = 20; ParentProcessId = 1; Name = 'simstack_runner.exe'; CommandLine = '"C:\tools\simstack_runner.exe" --resource=remote' }
        [pscustomobject]@{ ProcessId = 21; ParentProcessId = 20; Name = 'python.exe'; CommandLine = 'python.exe -m simstack_runner --resource remote' }
        [pscustomobject]@{ ProcessId = 30; ParentProcessId = 1; Name = 'uv.exe'; CommandLine = 'uv run simstack_runner --resource local-extra' }
        [pscustomobject]@{ ProcessId = 40; ParentProcessId = 1; Name = 'uv.exe'; CommandLine = 'uv run unrelated --note "simstack_runner --resource local"' }
        [pscustomobject]@{ ProcessId = 50; ParentProcessId = 1; Name = 'powershell.exe'; CommandLine = 'uv run simstack_runner --resource local' }
        [pscustomobject]@{ ProcessId = 70; ParentProcessId = 1; Name = 'powershell.exe'; CommandLine = 'C:\bad<path>\powershell.exe -Command unrelated' }
        [pscustomobject]@{ ProcessId = 71; ParentProcessId = 1; Name = 'uv.exe'; CommandLine = 'C:\bad<path>\uv.exe run simstack_runner --resource local' }
    )
}
function Stop-Process { param($Id, [switch]$Force, $ErrorAction) $global:stopped += $Id }
function uv { $global:commands += ,@('uv', $args) }
function python { $global:commands += ,@('python', $args); $global:LASTEXITCODE = 0; 'simstack=resolved-sha' }
function docker { $global:commands += ,@('docker', $args); $global:LASTEXITCODE = 0 }
function Start-Process { param($FilePath, $ArgumentList) $global:started += ,@($FilePath, $ArgumentList) }
function Write-Host { param($Object) $global:messages += [string]$Object }

& "$PSScriptRoot\..\scripts\update_packages.ps1"
if (($global:stopped | Sort-Object) -join ',' -ne '10,11,12,60,61') { throw "Default resource stopped incorrect processes: $($global:stopped -join ',')" }
$stopMessages = @($global:messages | Where-Object { $_ -like 'Stopped runner process *' } | Sort-Object)
if (($stopMessages -join '|') -ne "Stopped runner process 10 for resource 'local'|Stopped runner process 60 for resource 'local'") { throw 'Default resource was not reported once for each launcher chain' }
if ($global:commands.Count -ne 6) { throw 'Package update and container build commands were not all run' }
if ($global:commands[4][0] -ne 'python' -or $global:commands[4][1][0] -ne (Join-Path (Split-Path -Parent $PSScriptRoot) 'resolve_uv_git_shas.py') -or $global:commands[4][1][1] -ne (Join-Path (Split-Path -Parent $PSScriptRoot) 'pyproject.docker')) { throw 'Docker dependency SHA resolver was not invoked with pyproject.docker' }
if ($global:commands[5][0] -ne 'docker' -or ($global:commands[5][1] -join ' ') -notmatch 'build --build-arg UV_GIT_SHAS=simstack=resolved-sha -t oxdna:latest') { throw 'Container image was not built with resolved dependency SHAs' }
if (($global:commands[5][1] -join ' ') -match 'PACKAGE_VERSION') { throw 'Container build did not retain the Dockerfile package-version default' }
if ($global:commands[5][1][-1] -ne (Split-Path -Parent $PSScriptRoot)) { throw 'Container build did not use the repository root as its context' }
if ($global:started.Count -ne 1 -or $global:started[0][1][-1] -notmatch "--resource 'local'") { throw 'Default resource was not restarted' }

$global:stopped = @()
$global:commands = @()
$global:started = @()
$global:messages = @()
& "$PSScriptRoot\..\scripts\update_packages.ps1" -Resource remote
if (($global:stopped | Sort-Object) -join ',' -ne '20,21') { throw 'Selected resource stopped incorrect processes' }
$stopMessages = @($global:messages | Where-Object { $_ -like 'Stopped runner process *' } | Sort-Object)
if ($stopMessages.Count -ne 1 -or $stopMessages[0] -ne "Stopped runner process 20 for resource 'remote'") { throw 'Selected resource was not reported once for its launcher chain' }
if ($global:commands.Count -ne 6) { throw 'Package update and container build commands were not all run for selected resource' }
if ($global:started.Count -ne 1 -or $global:started[0][1][-1] -notmatch "--resource 'remote'") { throw 'Selected resource was not restarted' }

$global:started = @()
$global:messages = @()
function uv { throw 'Simulated update failure' }
try {
    & "$PSScriptRoot\..\scripts\update_packages.ps1" -Resource remote
    throw 'Expected update failure'
}
catch {
    if ($_.Exception.Message -ne 'Simulated update failure') { throw }
}
if ($global:started.Count -ne 1 -or $global:started[0][1][-1] -notmatch "--resource 'remote'") { throw 'Runner was not restarted after failure' }

$global:commands = @()
$global:started = @()
function uv { $global:commands += ,@('uv', $args) }
function python { $global:commands += ,@('python', $args); $global:LASTEXITCODE = 1 }
try {
    & "$PSScriptRoot\..\scripts\update_packages.ps1" -Resource remote
    throw 'Expected resolver failure'
}
catch {
    if ($_.Exception.Message -notmatch 'SHA resolver') { throw }
}
if ($global:commands.Count -ne 5 -or $global:commands[-1][0] -ne 'python' -or $global:started.Count -ne 1) { throw 'Resolver failure did not stop the build or restart the runner' }

$global:commands = @()
$global:started = @()
function python { $global:commands += ,@('python', $args); $global:LASTEXITCODE = 0; 'simstack=resolved-sha' }
function docker { $global:commands += ,@('docker', $args); $global:LASTEXITCODE = 1 }
try {
    & "$PSScriptRoot\..\scripts\update_packages.ps1" -Resource remote
    throw 'Expected Docker build failure'
}
catch {
    if ($_.Exception.Message -notmatch 'Docker build') { throw }
}
if ($global:commands.Count -ne 6 -or $global:commands[-1][0] -ne 'docker' -or $global:started.Count -ne 1) { throw 'Docker failure did not restart the runner' }

$global:LASTEXITCODE = 0
Write-Host 'Runner update tests passed'