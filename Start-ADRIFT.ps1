param([switch]$Prepare,[switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-AdriftCommand {
    param([string]$Executable,[string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Executable" }
}
if (!(Test-Path '.venv/Scripts/python.exe')) {
    Invoke-AdriftCommand uv @('venv','--python','3.12')
}
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
& $python -c "import numpy,fastapi,uvicorn,pyproj"
if ($LASTEXITCODE -ne 0) {
    Invoke-AdriftCommand uv @('pip','install','--python',$python,'-r','requirements.txt')
}
if ($Prepare) {
    Invoke-AdriftCommand $python @('-u','data_pipeline.py')
    Invoke-AdriftCommand $python @('-u','-m','adrift.data','bootstrap')
    Invoke-AdriftCommand $python @('-u','-m','adrift.data','wind','--splits','train','--days-per-month','7')
    Invoke-AdriftCommand $python @('-u','-m','adrift.data','wind','--splits','val','cal','dev','--days-per-month','5')
    Invoke-AdriftCommand $python @('-u','-m','adrift.data','wind','--splits','confirm','extra','--days-per-month','0')
    Write-Host 'Source and feature preparation complete. See README.md for the research training/evaluation commands.'
}
Push-Location web
try {
    Invoke-AdriftCommand pnpm @('install','--frozen-lockfile')
    Invoke-AdriftCommand pnpm @('build')
} finally { Pop-Location }
if (!$NoBrowser) { Start-Process 'http://127.0.0.1:8765' }
Invoke-AdriftCommand $python @('-m','uvicorn','app:app','--host','127.0.0.1','--port','8765')
