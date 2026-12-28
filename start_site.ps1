Set-Location -LiteralPath $PSScriptRoot
Write-Host "Starting Snake Lens for all devices..."
$pythonExe = "python"
if (Test-Path -LiteralPath "C:\tmp\snake-tf\Scripts\python.exe") {
  $pythonExe = "C:\tmp\snake-tf\Scripts\python.exe"
}
if ($pythonExe -eq "python" -and -not (Get-Command python -ErrorAction SilentlyContinue)) {
  Write-Host "Python was not found. Install Python 3.11+ and run: pip install -r requirements.txt"
  exit 1
}
$process = Start-Process -FilePath $pythonExe -ArgumentList "serve.py" -WorkingDirectory $PSScriptRoot -WindowStyle Minimized -PassThru
$url = "http://127.0.0.1:8000/api/health"
Write-Host "Waiting for the local server..."
for ($i = 0; $i -lt 90; $i++) {
  try {
    Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 2 | Out-Null
    Start-Process "http://127.0.0.1:8000/"
    Write-Host "Snake Lens is running at http://127.0.0.1:8000/"
    $lanIp = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
      $_.IPAddress -notlike "127.*" -and $_.PrefixOrigin -ne "WellKnown"
    } | Select-Object -First 1 -ExpandProperty IPAddress)
    if ($lanIp) {
      Write-Host "Open this on phones/tablets on the same Wi-Fi: http://$lanIp`:8000/"
    }
    exit 0
  } catch {
    Start-Sleep -Seconds 1
  }
}
Write-Host "The server did not start. Check server.err.log for details."
exit 1
