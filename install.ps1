param([switch]$WorkerOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

py -3.13 --version *> $null
$Version = if ($LASTEXITCODE -eq 0) { '-3.13' } else { '-3.12' }
py $Version -m venv .venv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$Python = Join-Path $PWD '.venv\Scripts\python.exe'
& $Python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu -c constraints.txt
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $Python -m pip install -r requirements.txt
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $Python -m pip check
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$env:HF_HUB_DISABLE_XET = '1'
& $Python -m xray.checkpoint
if ($LASTEXITCODE) { exit $LASTEXITCODE }

if (-not $WorkerOnly) {
    npm.cmd --prefix web ci
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    npm.cmd --prefix web run build
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
