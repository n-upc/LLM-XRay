param(
    [ValidateSet('web', 'worker', 'reference', 'validate')][string]$Mode = 'web',
    [string]$Bind = '127.0.0.1',
    [int]$Port = 0,
    [int]$Threads = 4
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$Python = Join-Path $PWD '.venv\Scripts\python.exe'
switch ($Mode) {
    'web' {
        if ($Port -eq 0) { $Port = 8000 }
        & $Python -m xray.server --port $Port --threads $Threads
    }
    'worker' {
        if ($Port -eq 0) { $Port = 8765 }
        & $Python -m xray.worker --bind $Bind --port $Port --threads $Threads
    }
    'reference' { & $Python -m xray.reference --threads $Threads }
    'validate' { & $Python -m xray.validate --threads $Threads }
}
exit $LASTEXITCODE
