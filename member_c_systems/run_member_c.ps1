# First run needs internet once (pip install). After that everything works offline.
# If Windows blocks this file, run:
#   powershell -ExecutionPolicy Bypass -File .\run_member_c.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install -r ..\requirements.txt
    if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force .venv; throw "Install failed. Check the internet connection and run this again." }
}
& .\.venv\Scripts\python.exe -m pytest tests -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed. Fix them before the demo." }
Start-Process "http://127.0.0.1:8000"
& .\.venv\Scripts\python.exe -m scanner.cli serve
