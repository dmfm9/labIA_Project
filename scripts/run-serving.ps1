param(
    [string]$RunId
)

$ErrorActionPreference = "Stop"
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$mlrunsPath = Join-Path $repositoryRoot "mlruns"
$python = Join-Path $repositoryRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python"
}

if (-not (Test-Path $mlrunsPath)) {
    throw "MLflow store not found at $mlrunsPath"
}

if (-not $RunId) {
    $run = Get-ChildItem -Path $mlrunsPath -Directory |
        Where-Object { $_.Name -ne ".trash" } |
        ForEach-Object {
            Get-ChildItem -Path $_.FullName -Directory |
                Where-Object { $_.Name -match "^[0-9a-f]{32}$" }
        } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1

    if (-not $run) {
        throw "No MLflow runs were found in $mlrunsPath"
    }

    $RunId = $run.Name
}

$env:MLFLOW_TRACKING_URI = "file:///$($mlrunsPath.Replace('\', '/'))"
$env:MODEL_URI = "runs:/$RunId/model"
$env:PORT = "8080"

Write-Host "Using MLflow run: $RunId"
Write-Host "Serving at: http://127.0.0.1:$env:PORT"

& $python -m flask --app serving.app:app run --host 127.0.0.1 --port $env:PORT
