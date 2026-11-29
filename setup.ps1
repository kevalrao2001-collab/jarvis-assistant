# JARVIS setup — installs Python deps and the offline Piper voice.
# Run with:  powershell -ExecutionPolicy Bypass -File setup.ps1

$ErrorActionPreference = "Stop"
Write-Host "=== JARVIS setup ===" -ForegroundColor Cyan

Write-Host "`n[1/4] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

Write-Host "`n[2/4] Installing Python requirements..." -ForegroundColor Yellow
python -m pip install -r requirements.txt

Write-Host "`n[3/4] Downloading offline Piper voice (en_US-lessac-medium)..." -ForegroundColor Yellow
python -m piper.download_voices en_US-lessac-medium --data-dir "$env:USERPROFILE\.local\share\piper"

Write-Host "`n[4/4] Verifying Ollama..." -ForegroundColor Yellow
try {
    $tags = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 4
    Write-Host ("Ollama OK. Models: " + (($tags.models | ForEach-Object { $_.name }) -join ", ")) -ForegroundColor Green
} catch {
    Write-Host "Ollama is not running. Start it with:  ollama serve" -ForegroundColor Red
}

Write-Host "`nDone. Launch with:  python run.py" -ForegroundColor Cyan
Write-Host "First run downloads the Whisper model (~150MB-1.5GB) and warms up." -ForegroundColor DarkGray
