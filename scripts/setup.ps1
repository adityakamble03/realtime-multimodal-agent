# One-shot setup on Windows (PowerShell 5+). Creates a Python 3.12 venv, installs
# pinned dependencies (PyTorch CUDA 12.8 wheels), downloads the models,
# generates the benchmark media and runs the tests.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -NoBench
#
# Big files (venv ~6 GB, models ~5 GB) go to $env:RTMA_DATA_DIR (default
# ~\.rtma), outside the repository, so cloud-synced folders stay small.
param([switch]$NoBench)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Data = if ($env:RTMA_DATA_DIR) { $env:RTMA_DATA_DIR } else { Join-Path $HOME ".rtma" }
$Venv = Join-Path $Data "venv"
$Py = Join-Path $Venv "Scripts\python.exe"
New-Item -ItemType Directory -Force $Data | Out-Null

if (-not (Test-Path $Py)) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv --python 3.12 $Venv
        uv pip install --python $Py pip
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv $Venv
    } else {
        throw "Need Python 3.12 (py launcher) or uv: https://docs.astral.sh/uv/"
    }
}
Push-Location $Repo
try {
    & $Py -m pip install --upgrade pip
    & $Py -m pip install -r requirements.txt -r requirements-dev.txt
    if ($NoBench) { & $Py scripts\download_models.py } else { & $Py scripts\download_models.py --bench }
    if (-not $NoBench) { & $Py -m bench.synth }
    & $Py -m pytest -q
    Write-Host ""
    Write-Host "Ready. Start the agent:  & '$Py' -m rtma   then open http://127.0.0.1:8765"
} finally { Pop-Location }
