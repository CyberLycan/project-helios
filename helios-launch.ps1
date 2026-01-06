<#
  Helios ML Launchpad
  Starts Prometheus, ML Exporter, and verifies all telemetry sources.
  Prints port status summary before launching Grafana and Prometheus Alerts UI.
#>

Write-Host "`n=== Helios ML Launchpad ===`n" -ForegroundColor Cyan

# --- CONFIG ---
$venvPath = "E:\helios-local\venv310\Scripts\activate.ps1"
$scriptsPath = "E:\helios-local\scripts"
$prometheusPath = "E:\prometheus\prometheus.exe"
$prometheusConfig = "E:\prometheus\prometheus.yml"
$grafanaURL = "http://localhost:3000"
$promAlertsURL = "http://localhost:9090/alerts"
$alertmanagerURL = "http://localhost:9093"

# --- Ports ---
$ports = @{
    "CSV Bridge"        = 8005
    "GPU Exporter"      = 9835
    "Windows Exporter"  = 9182
    "ML Exporter"       = 8000
    "Live Predictions"  = 8010
    "Prometheus"        = 9090
    "Alertmanager"      = 9093
    "Grafana"           = 3000
}

# --- Function: Check port usage ---
function Get-PortStatus {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
    if ($conn) {
        $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
        return "$Port → Active ($($proc.ProcessName))"
    } else {
        return "$Port → Inactive"
    }
}

# --- Step 1: Check port status ---
Write-Host "[1/5] Checking Helios ports..." -ForegroundColor Yellow
foreach ($name in $ports.Keys) {
    Write-Host ("  " + $name.PadRight(18) + ": " + (Get-PortStatus -Port $ports[$name]))
}

# --- Step 2: Start Prometheus if needed ---
Write-Host "`n[2/5] Ensuring Prometheus is running..." -ForegroundColor Yellow
$promPort = $ports["Prometheus"]
if (-not (Get-NetTCPConnection -LocalPort $promPort -ErrorAction SilentlyContinue)) {
    Write-Host "Starting Prometheus on port $promPort..." -ForegroundColor Gray
    Start-Process -NoNewWindow -FilePath $prometheusPath -ArgumentList "--config.file=$prometheusConfig"
    Start-Sleep -Seconds 3
    Write-Host "Prometheus started." -ForegroundColor Green
} else {
    Write-Host "Prometheus already active." -ForegroundColor Gray
}

# --- Step 3: Start ML Exporter (Integrated Prediction Service) ---
Write-Host "`n[3/5] Launching ML Forecasting Exporter..." -ForegroundColor Yellow
$mlPort = $ports["ML Exporter"]
if (-not (Get-NetTCPConnection -LocalPort $mlPort -ErrorAction SilentlyContinue)) {
    Write-Host "Activating virtual environment and launching integrated_prediction_service.py..." -ForegroundColor Gray
    & $venvPath
    Set-Location $scriptsPath
    Start-Process -NoNewWindow powershell -ArgumentList "-Command", "python integrated_prediction_service.py --dataset-folder ec2_metrics --dataset-file system_performance_metrics --model-type linear_regression --data-path ../datasets/ec2_metrics/system_performance_metrics.csv --exporter-port $mlPort --update-interval 60"
    Start-Sleep -Seconds 3
    Write-Host "ML Exporter started on port $mlPort." -ForegroundColor Green
} else {
    Write-Host "ML Exporter already active on port $mlPort." -ForegroundColor Gray
}

# --- Step 4: Check Alertmanager Status ---
Write-Host "`n[4/5] Checking Alertmanager status..." -ForegroundColor Yellow
$alertPort = $ports["Alertmanager"]
if (-not (Get-NetTCPConnection -LocalPort $alertPort -ErrorAction SilentlyContinue)) {
    Write-Host "Alertmanager (port $alertPort) appears inactive. Ensure it's running via Docker or manually." -ForegroundColor Red
} else {
    Write-Host "Alertmanager active on port $alertPort." -ForegroundColor Green
}

# --- Step 5: Final port summary ---
Start-Sleep -Seconds 5
Write-Host "`n[5/5] Final Port Status:" -ForegroundColor Yellow
foreach ($name in $ports.Keys) {
    Write-Host ("  " + $name.PadRight(18) + ": " + (Get-PortStatus -Port $ports[$name]))
}

Write-Host "`nHelios system services are online." -ForegroundColor Cyan
Write-Host "Opening Grafana and Prometheus Alerts dashboards..." -ForegroundColor Green
Start-Sleep -Seconds 2
Start-Process $grafanaURL
Start-Process $promAlertsURL
Start-Process $alertmanagerURL
Write-Host "`nReady! View at:`n - Grafana: $grafanaURL`n - Prometheus Alerts: $promAlertsURL`n - Alertmanager: $alertmanagerURL`n" -ForegroundColor Cyan
