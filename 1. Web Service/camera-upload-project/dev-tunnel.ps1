param(
  [int]$Port = 3000
)

$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
  Get-Content $envFile | ForEach-Object {
    if ($_ -match "^\s*#") { return }
    if ($_ -match "^\s*$") { return }
    $parts = $_ -split "=", 2
    if ($parts.Length -eq 2) {
      $name = $parts[0].Trim()
      $value = $parts[1].Trim()
      [Environment]::SetEnvironmentVariable($name, $value, "Process")
    }
  }
}

if ($env:NGROK_PORT -and -not $PSBoundParameters.ContainsKey("Port")) {
  $Port = [int]$env:NGROK_PORT
}

if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
  Write-Error "ngrok CLI is not installed or not in PATH. Install from https://ngrok.com/download"
  exit 1
}

if (-not $env:NGROK_AUTHTOKEN) {
  Write-Error "NGROK_AUTHTOKEN is not set. Create .env from .env.example and add your token."
  exit 1
}

ngrok config add-authtoken $env:NGROK_AUTHTOKEN | Out-Null

Write-Host "Starting ngrok tunnel for http://localhost:$Port ..."
$stdoutLog = ".ngrok.log"
$stderrLog = ".ngrok.err.log"
$ngrok = Start-Process -FilePath "ngrok" -ArgumentList "http $Port --log=stdout" -PassThru -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog

try {
  $url = $null
  for ($i = 0; $i -lt 40 -and -not $url; $i++) {
    Start-Sleep -Seconds 1
    try {
      $tunnels = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 1
      $url = ($tunnels.tunnels | Where-Object { $_.public_url -like "https://*" } | Select-Object -First 1).public_url
    } catch {
      # wait until API is ready
    }
  }

  if ($url) {
    Write-Host ""
    Write-Host "Tunnel ready:"
    Write-Host $url
    Write-Host ""
    Write-Host "Open this HTTPS URL on your phone."
  } else {
    Write-Warning "Could not detect ngrok HTTPS URL automatically. See .ngrok.log/.ngrok.err.log or http://127.0.0.1:4040"
  }

  Write-Host "Press Ctrl+C to stop the tunnel."
  Wait-Process -Id $ngrok.Id
} finally {
  if (-not $ngrok.HasExited) {
    Stop-Process -Id $ngrok.Id -Force
  }
}
