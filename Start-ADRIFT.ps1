param([switch]$Prepare,[switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Invoke-Checked {
    param([string]$Executable,[string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Executable" }
}
if (!(Test-Path '.venv/Scripts/python.exe')) {
    Invoke-Checked uv @('venv','--python','3.12')
}
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
& $python -c "import numpy, scipy, sklearn, fastapi, uvicorn, pyproj, h5py, polars, shapely, duckdb, httpx; assert sklearn.__version__ == '1.8.0'"
if ($LASTEXITCODE -ne 0) {
    Invoke-Checked uv @('pip','install','--python',$python,'-r','requirements-lock.txt')
}
& $python -c "import torch"
if ($LASTEXITCODE -ne 0) {
    Invoke-Checked uv @('pip','install','--python',$python,'torch==2.11.0','--index-url','https://download.pytorch.org/whl/cu128')
}
if ($Prepare -or !(Test-Path 'data/test.npz') -or !(Test-Path 'data/train.npz') -or !(Test-Path 'data/val.npz') -or !(Test-Path 'data/cal.npz')) {
    Invoke-Checked $python @('-u','data_pipeline.py')
}
if ($Prepare -or !(Test-Path 'artifacts/models/metrics.json') -or !(Test-Path 'artifacts/models/calibration.pkl')) {
    if (!$Prepare -and (Test-Path 'artifacts/models/resume.pt')) {
        Invoke-Checked $python @('-u','train.py','--resume')
    } else {
        Invoke-Checked $python @('-u','train.py')
    }
}
if ($Prepare -or !(Test-Path 'artifacts/results.json')) {
    Invoke-Checked $python @('-u','evaluate.py')
}
if (!(Test-Path 'artifacts/dataset-manifest.json')) {
    Copy-Item -LiteralPath 'data/manifest.json' -Destination 'artifacts/dataset-manifest.json'
}
if ($Prepare -or !(Test-Path 'artifacts/performance.json')) {
    Invoke-Checked $python @('-u','benchmark.py')
}
Invoke-Checked $python @('report.py')
Push-Location web
try {
    Invoke-Checked pnpm @('install','--frozen-lockfile')
    Invoke-Checked pnpm @('build')
} finally { Pop-Location }
if (!$NoBrowser) { Start-Process 'http://127.0.0.1:8765' }
Invoke-Checked $python @('-m','uvicorn','app:app','--host','127.0.0.1','--port','8765')
