# open_lab.ps1 - open the reliability lab running on the server in your browser.
#
# Usage:  powershell -ExecutionPolicy Bypass -File .\open_lab.ps1
# Keeps an SSH tunnel open (localhost:8000 -> server:8000). Close this window to stop the tunnel;
# the lab itself keeps running on the server.
param([string]$Server = "inesc-g07", [int]$Port = 8000)
Write-Host "Opening the tunnel to $Server ... (enter your password if asked, then keep this window open)" -ForegroundColor Cyan
Start-Job -ScriptBlock { param($p) Start-Sleep -Seconds 4; Start-Process "http://localhost:$p" } -ArgumentList $Port | Out-Null
ssh -N -L "${Port}:localhost:${Port}" $Server
