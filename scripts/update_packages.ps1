param(
    [ValidateNotNullOrEmpty()]
    [string]$Resource = "local"
)

$repo = Split-Path -Parent $PSScriptRoot
$processes = @(Get-CimInstance Win32_Process)

function Get-CommandLineTokens {
    param([string]$CommandLine)

    return @(
        [regex]::Matches($CommandLine, '"([^"]*)"|''([^'']*)''|(\S+)') | ForEach-Object {
            if ($_.Groups[1].Success) { $_.Groups[1].Value }
            elseif ($_.Groups[2].Success) { $_.Groups[2].Value }
            else { $_.Groups[3].Value }
        }
    )
}

function Get-SafeFileName {
    param([string]$Path)

    try {
        return [IO.Path]::GetFileName($Path).ToLowerInvariant()
    }
    catch {
        if ($_.Exception -is [ArgumentException] -or $_.Exception.InnerException -is [ArgumentException]) {
            return ''
        }
        throw
    }
}

function Test-SimstackRunnerEntryPoint {
    param([string]$Token)

    $name = Get-SafeFileName $Token
    return $name -match '^simstack_runner(?:\.exe|-script\.py|\.py)?$' -or
        ($name -eq '__main__.py' -and $Token -match '(?i)(?:^|[\\/])simstack_runner[\\/]__main__\.py$')
}

function Get-SimstackRunnerEntryPointIndex {
    param([string]$ProcessName, [string[]]$Tokens)

    if ($Tokens.Count -eq 0) { return -1 }

    $commandName = Get-SafeFileName $Tokens[0]
    if ($ProcessName -match '^uv(?:\.exe)?$' -and $commandName -match '^uv(?:\.exe)?$') {
        if ($Tokens.Count -gt 2 -and $Tokens[1] -ieq 'run' -and (Test-SimstackRunnerEntryPoint $Tokens[2])) {
            return 2
        }
        return -1
    }

    if ($ProcessName -match '^simstack_runner(?:\.exe)?$' -and (Test-SimstackRunnerEntryPoint $Tokens[0])) {
        return 0
    }

    if ($ProcessName -match '^pythonw?(?:\.exe)?$' -and $commandName -match '^pythonw?(?:\.exe)?$') {
        if ($Tokens.Count -gt 2 -and $Tokens[1] -ieq '-m' -and $Tokens[2] -ieq 'simstack_runner') {
            return 2
        }
        if ($Tokens.Count -gt 1 -and (Test-SimstackRunnerEntryPoint $Tokens[1])) {
            return 1
        }
    }
    return -1
}

function Test-RunnerResource {
    param([string[]]$Tokens, [int]$EntryPointIndex, [string]$ExpectedResource)

    for ($index = $EntryPointIndex + 1; $index -lt $Tokens.Count; $index++) {
        if ($Tokens[$index] -ieq '--resource') {
            return $index + 1 -lt $Tokens.Count -and $Tokens[$index + 1] -ieq $ExpectedResource
        }
        if ($Tokens[$index] -match '(?i)^--resource=(.*)$') {
            return $Matches[1] -ieq $ExpectedResource
        }
    }
    return $false
}

$runners = @()
foreach ($process in $processes) {
    $processName = Get-SafeFileName ([string]$process.Name)
    if ($processName -notmatch '^(?:uv(?:\.exe)?|simstack_runner(?:\.exe)?|pythonw?(?:\.exe)?)$') { continue }

    $tokens = @(Get-CommandLineTokens ([string]$process.CommandLine))
    $entryPointIndex = Get-SimstackRunnerEntryPointIndex $processName $tokens
    if ($entryPointIndex -ge 0 -and (Test-RunnerResource $tokens $entryPointIndex $Resource)) {
        $runners += $process
    }
}

# Stop only matching runner launchers; multiple launcher processes can represent one runner.
$runnerById = @{}
foreach ($runner in $runners) { $runnerById[[int]$runner.ProcessId] = $runner }
$chains = @{}
foreach ($runner in $runners) {
    $root = $runner
    $parentId = [int]$runner.ParentProcessId
    $visited = @{}
    while ($runnerById.ContainsKey($parentId) -and -not $visited.ContainsKey($parentId)) {
        $visited[$parentId] = $true
        $root = $runnerById[$parentId]
        $parentId = [int]$root.ParentProcessId
    }

    $rootId = [int]$root.ProcessId
    if (-not $chains.ContainsKey($rootId)) { $chains[$rootId] = New-Object System.Collections.ArrayList }
    [void]$chains[$rootId].Add($runner)
}

foreach ($rootId in $chains.Keys) {
    $chain = @($chains[$rootId])
    foreach ($runner in $chain) {
        $id = [int]$runner.ProcessId
        try {
            Stop-Process -Id $id -Force -ErrorAction Stop
        }
        catch {
            if (Get-Process -Id $id -ErrorAction SilentlyContinue) { throw }
        }
    }
    Write-Host "Stopped runner process $rootId for resource '$Resource'"
}

try {
    echo "upgrade simstack"
    uv lock --upgrade-package simstack
    echo "upgrade oxdna"
    uv lock --upgrade-package oxdna
    echo "model-table"
    uv run create_model_table
    echo "node-table"
    uv run create_node_table

    echo "resolve Docker dependency SHAs"
    $uvGitShas = & python (Join-Path $repo "resolve_uv_git_shas.py") (Join-Path $repo "pyproject.docker")
    if ($LASTEXITCODE -ne 0) { throw "Docker dependency SHA resolver failed with exit code $LASTEXITCODE" }

    echo "rebuild container"
    docker build --build-arg "UV_GIT_SHAS=$uvGitShas" -t oxdna:latest $repo
    if ($LASTEXITCODE -ne 0) { throw "Docker build failed with exit code $LASTEXITCODE" }
}
finally {
    $quotedRepo = $repo.Replace("'", "''")
    $quotedResource = $Resource.Replace("'", "''")
    $command = "`$Host.UI.RawUI.WindowTitle = 'simstack-runner'; Set-Location -LiteralPath '$quotedRepo'; uv run simstack_runner --resource '$quotedResource' --pull false"
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-Command", $command)
    Write-Host "Started runner for resource '$Resource'"
}





