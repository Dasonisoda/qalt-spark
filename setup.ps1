[CmdletBinding()]
param(
    [switch]$Build,
    [switch]$SkipVenv,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not $SkipVenv) {
        if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe" -PathType Leaf)) {
            & $Python -m venv .venv
            if ($LASTEXITCODE) { throw "Cannot create .venv. Check Python 3.10+ and the venv module." }
        }
        $Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    }
    & $Python -m pip install --quiet --upgrade pip
    if ($LASTEXITCODE) { throw "pip upgrade failed." }
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE) { throw "Runtime dependency installation failed." }

    $config = Join-Path $PSScriptRoot "qalt.json"
    if (-not (Test-Path -LiteralPath $config)) {
        [IO.File]::Copy((Join-Path $PSScriptRoot "qalt.example.json"), $config, $false)
    }
    if ($Build) {
        & .\build.cmd --universal
        if ($LASTEXITCODE) { throw "Build failed. Run .\qalt.cmd doctor from Developer PowerShell for VS." }
    }
    & .\qalt.cmd doctor
    if ($LASTEXITCODE) { throw "Could not run QALT doctor." }
    Write-Host "1. Set the model paths and default_model in qalt.json (see README.md)."
    Write-Host "2. Run .\qalt-tray.cmd and open http://127.0.0.1:8089/."
} finally {
    Pop-Location
}
