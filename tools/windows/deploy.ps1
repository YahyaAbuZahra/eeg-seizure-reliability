# deploy.ps1 - install the newest version of the project on the lab server in one step.
#
# Usage (PowerShell, in the folder where this file is):
#     powershell -ExecutionPolicy Bypass -File .\deploy.ps1
#     powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -Gpu 4
# What it does:
#   1. finds the newest eeg-reliability-v*.zip in Downloads or Desktop
#   2. uploads it to the server
#   3. unpacks it over ~/eeg-reliability (code only; data, results and logs are not in the zip)
#   4. runs scripts/update_server.sh on the server: tests, then restarts the lab
param([string]$Server = "inesc-g07", [string]$Gpu = "5")
$ErrorActionPreference = "Stop"

$zip = Get-ChildItem -Path "$HOME\Downloads", "$HOME\Desktop" -Filter "eeg-reliability-v*.zip" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $zip) {
    Write-Host "No eeg-reliability-v*.zip found in Downloads or Desktop." -ForegroundColor Red
    exit 1
}
Write-Host "Newest version: $($zip.Name)  ($([math]::Round($zip.Length / 1KB)) KB, $($zip.LastWriteTime))"

Write-Host "[1/2] Uploading to $Server ..." -ForegroundColor Cyan
scp $zip.FullName "${Server}:~/eeg-reliability-update.zip"
if ($LASTEXITCODE -ne 0) { Write-Host "Upload failed." -ForegroundColor Red; exit 1 }

Write-Host "[2/2] Installing, testing and restarting the lab on the server ..." -ForegroundColor Cyan
ssh $Server "cd ~ && unzip -o -q eeg-reliability-update.zip && bash eeg-reliability/scripts/update_server.sh $Gpu"
if ($LASTEXITCODE -ne 0) { Write-Host "Something failed on the server - see the messages above." -ForegroundColor Red; exit 1 }

Write-Host "Done. To open the lab run: powershell -ExecutionPolicy Bypass -File .\open_lab.ps1" -ForegroundColor Green
