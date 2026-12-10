param(
    [string]$Config = "train_config.json",
    [int]$MaxCycles = 0,
    [double]$RefreshSeconds = 2.0
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$TrainArgs = @("train_gait_model.py", "--config", $Config, "--continuous")
if ($MaxCycles -gt 0) {
    $TrainArgs += @("--max-cycles", $MaxCycles)
}

Write-Host "Starting continuous training in background..." -ForegroundColor Cyan
$TrainProc = Start-Process -FilePath "python" -ArgumentList $TrainArgs -WorkingDirectory $ScriptDir -NoNewWindow -PassThru

try {
    Write-Host "Launching live monitor (Ctrl+C stops both monitor and training)..." -ForegroundColor Green
    Start-Sleep -Seconds 1
    python monitor_training.py --config $Config --interval $RefreshSeconds
}
finally {
    if ($TrainProc -and -not $TrainProc.HasExited) {
        Write-Host "`nStopping background training process (PID $($TrainProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $TrainProc.Id -Force -ErrorAction SilentlyContinue
    }
}
