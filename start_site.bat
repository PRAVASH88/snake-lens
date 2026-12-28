@echo off
cd /d "%~dp0"
echo Starting Snake Lens for all devices...
echo.
set "PYTHON_EXE=python"
if exist "C:\tmp\snake-tf\Scripts\python.exe" set "PYTHON_EXE=C:\tmp\snake-tf\Scripts\python.exe"
where "%PYTHON_EXE%" >nul 2>nul
if errorlevel 1 if not exist "%PYTHON_EXE%" (
  echo Python was not found. Install Python 3.11+ and run: pip install -r requirements.txt
  pause
  exit /b 1
)
start "Snake Lens Server" /min "%PYTHON_EXE%" serve.py
echo Waiting for the local server...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$url='http://127.0.0.1:8000/api/health'; for ($i=0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 2 | Out-Null; exit 0 } catch { Start-Sleep -Seconds 1 } }; exit 1"
if errorlevel 1 (
  echo The server did not start. Check server.err.log for details.
  pause
  exit /b 1
)
start "" http://127.0.0.1:8000/
echo Snake Lens is running at http://127.0.0.1:8000/
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ip=(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.PrefixOrigin -ne 'WellKnown' } | Select-Object -First 1 -ExpandProperty IPAddress); if ($ip) { Write-Host ('Open this on phones/tablets on the same Wi-Fi: http://' + $ip + ':8000/') }"
pause
