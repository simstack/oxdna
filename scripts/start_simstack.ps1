# Start the UI, the server, and the local runner, each in its own window.
# The checkouts on disk use hyphens:
#   ..\..\WebstormProjects\simstack_ui-ww-new-features
#   ..\simstack-server-ww-new-features

$repo = Split-Path -Parent $PSScriptRoot
if (-not $repo) {
    throw "repo root is required"
}

$ui = Join-Path $repo "..\..\WebstormProjects\simstack_ui-ww-new-features"
$server = Join-Path $repo "..\simstack-server-ww-new-features"

foreach ($entry in @(
        @{ Label = "simstack-ui"; Path = $ui },
        @{ Label = "simstack-server"; Path = $server }
    )) {
    if (-not (Test-Path -LiteralPath $entry.Path -PathType Container)) {
        throw "$($entry.Label) directory not found: $($entry.Path)"
    }
}

$ui = (Resolve-Path -LiteralPath $ui).Path
$server = (Resolve-Path -LiteralPath $server).Path

$processes = @(
    @{
        Title = "simstack-ui"
        Directory = $ui
        Command = "npm run dev"
    },
    @{
        Title = "simstack-server"
        Directory = $server
        Command = "uv run uvicorn server.simstack_server:app --reload --host 0.0.0.0 --port 8000"
    },
    @{
        Title = "simstack-runner"
        Directory = $repo
        Command = "uv run simstack_runner --resource local --pull false"
    }
)

foreach ($process in $processes) {
    $command = "`$Host.UI.RawUI.WindowTitle = '$($process.Title)'; Set-Location -LiteralPath '$($process.Directory)'; $($process.Command)"
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-Command", $command)
    Write-Host "$($process.Title): $($process.Directory)"
}
