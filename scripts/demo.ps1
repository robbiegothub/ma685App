# One-command demo: API on :8000 (trained model if a run exists, else mock) + Streamlit front end on :8501.
# Waits until both are healthy, opens the browser, and stops both on Ctrl+C.
# Usage:  .\scripts\demo.ps1 [-Mock] [-NoBrowser] [-ApiPort 8000] [-UiPort 8501]
# Synthetic data only. Research prototype, not for clinical use.
param(
    [switch]$Mock,
    [switch]$NoBrowser,
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501,
    [int]$TimeoutSec = 90
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv python not found at $py (create .venv and install requirements first)" }

function Test-Url([string]$url) {
    try { $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2; return $r.StatusCode -eq 200 }
    catch { return $false }
}
function Test-PortBusy([int]$port) {
    $c = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    return $null -ne $c
}
function Stop-Tree($proc) {
    if ($proc -and -not $proc.HasExited) { & taskkill.exe /PID $proc.Id /T /F *> $null }
}

foreach ($p in @($ApiPort, $UiPort)) {
    if (Test-PortBusy $p) { throw "Port $p is already in use. Stop whatever is listening there, or pass -ApiPort/-UiPort." }
}

# API mode: trained model if runs\latest.txt points to an existing run, else mock (or -Mock to force).
$latest = Join-Path $root "runs\latest.txt"
$useMock = $Mock.IsPresent
if (-not $useMock) {
    $runId = if (Test-Path $latest) { (Get-Content $latest -TotalCount 1).Trim() } else { "" }
    if (-not $runId -or -not (Test-Path (Join-Path $root "runs\$runId"))) { $useMock = $true }
}
$logDir = Join-Path ([System.IO.Path]::GetTempPath()) "ma685-demo"
New-Item -ItemType Directory -Force $logDir | Out-Null

$api = $null; $ui = $null
$oldMock = $env:MA685_MOCK; $oldUrl = $env:MA685_API_URL
try {
    if ($useMock) { $env:MA685_MOCK = "1"; $mode = "mock" } else { Remove-Item Env:MA685_MOCK -ErrorAction SilentlyContinue; $mode = "trained model ($runId)" }
    $env:MA685_API_URL = "http://127.0.0.1:$ApiPort"
    Write-Host "== Starting API on :$ApiPort ($mode). Log: $logDir\api.log"
    $api = Start-Process -FilePath $py -ArgumentList @("-m", "ma685", "serve", "--host", "127.0.0.1", "--port", "$ApiPort") `
        -WorkingDirectory $root -PassThru -NoNewWindow `
        -RedirectStandardOutput "$logDir\api.log" -RedirectStandardError "$logDir\api.err.log"
    Write-Host "== Starting Streamlit on :$UiPort. Log: $logDir\ui.log"
    $ui = Start-Process -FilePath $py -ArgumentList @("-m", "streamlit", "run", "frontend\app.py",
        "--server.port", "$UiPort", "--server.address", "127.0.0.1", "--server.headless", "true",
        "--browser.gatherUsageStats", "false", "--theme.base", "light") `
        -WorkingDirectory $root -PassThru -NoNewWindow `
        -RedirectStandardOutput "$logDir\ui.log" -RedirectStandardError "$logDir\ui.err.log"

    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $apiOk = $false; $uiOk = $false
    while ((Get-Date) -lt $deadline -and -not ($apiOk -and $uiOk)) {
        if ($api.HasExited) { throw "API exited early (code $($api.ExitCode)). See $logDir\api.err.log" }
        if ($ui.HasExited) { throw "Streamlit exited early (code $($ui.ExitCode)). See $logDir\ui.err.log" }
        if (-not $apiOk) { $apiOk = Test-Url "http://127.0.0.1:$ApiPort/health" }
        if (-not $uiOk) { $uiOk = Test-Url "http://127.0.0.1:$UiPort/_stcore/health" }
        if (-not ($apiOk -and $uiOk)) { Start-Sleep -Milliseconds 500 }
    }
    if (-not ($apiOk -and $uiOk)) { throw "Timed out after $TimeoutSec s (API healthy: $apiOk, UI healthy: $uiOk). See logs in $logDir" }

    $url = "http://localhost:$UiPort"
    Write-Host "== Ready: API http://127.0.0.1:$ApiPort (docs: /docs) | App $url"
    Write-Host "== Press Ctrl+C to stop both."
    if (-not $NoBrowser) { Start-Process $url }
    while (-not $api.HasExited -and -not $ui.HasExited) { Start-Sleep -Seconds 1 }
    Write-Warning "A server stopped on its own; shutting down the other. Logs: $logDir"
}
finally {
    Write-Host "== Stopping servers"
    Stop-Tree $ui
    Stop-Tree $api
    $env:MA685_MOCK = $oldMock; $env:MA685_API_URL = $oldUrl
}
