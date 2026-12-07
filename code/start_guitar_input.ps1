$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $python = "python"
}
$bridgeArgs = $args
if ($bridgeArgs.Count -eq 0) {
    $bridgeArgs = @("list")
}
& $python (Join-Path $project "code/guitar_midi.py") @bridgeArgs
exit $LASTEXITCODE
