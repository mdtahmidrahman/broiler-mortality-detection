# Launch BroilerVision Studio (FastAPI)
Set-Location $PSScriptRoot

$pyExe = "python"
$pyArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.14 -c "import torch" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $pyExe = "py"
        $pyArgs = @("-3.14")
    }
}

Write-Host "Using Python: $pyExe $($pyArgs -join ' ')" -ForegroundColor Cyan

& $pyExe @pyArgs -c "import fastapi, multipart, uvicorn, lap" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing missing packages (fastapi, python-multipart, uvicorn, lapx)..." -ForegroundColor Yellow
    & $pyExe @pyArgs -m pip install fastapi python-multipart uvicorn lapx
}

Write-Host "Starting BroilerVision Studio at http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8000"
& $pyExe @pyArgs -m uvicorn app:app --host 127.0.0.1 --port 8000
