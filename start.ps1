$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$frontend = Join-Path $projectRoot 'frontend'

if (-not (Test-Path $python)) {
  throw "Python environment not found at $python. Create it and install requirements first."
}

$null = & $python -c "import fastapi, uvicorn, numpy, pandas, sklearn, xgboost, joblib"
if ($LASTEXITCODE -ne 0) {
  throw 'The project Python environment is not ready. Follow the Python setup steps in README.md.'
}

$nodeVersionText = (& node.exe -p "process.versions.node").Trim()
if ([version]$nodeVersionText -lt [version]'22.15.0') {
  throw "Node.js 22.15.0 or newer is required. Found $nodeVersionText."
}

$npm = (Get-Command npm.cmd -ErrorAction Stop).Source
if (-not (Test-Path (Join-Path $frontend 'node_modules'))) {
  throw 'Frontend packages are not installed. Run npm ci in the frontend directory first.'
}

Start-Process -FilePath $python -ArgumentList @(
  '-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000'
) -WorkingDirectory $projectRoot
Start-Process -FilePath $npm -ArgumentList @('run', 'dev') -WorkingDirectory $frontend

Write-Host 'Started the local API at http://127.0.0.1:8000 and frontend at http://127.0.0.1:5173.'
Write-Host 'Use the two launched terminal windows to stop each process.'
