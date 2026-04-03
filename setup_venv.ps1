# One-time setup: create venv (if missing) and install requirements.
# Usage (PowerShell, from this folder): .\setup_venv.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path "venv\Scripts\python.exe")) {
    python -m venv venv
}
& .\venv\Scripts\pip.exe install --upgrade pip
& .\venv\Scripts\pip.exe install -r requirements.txt
Write-Host ""
Write-Host "Activate the environment, then run the assignment:"
Write-Host "  .\venv\Scripts\Activate.ps1"
Write-Host "  python dnn_assignment.py"
