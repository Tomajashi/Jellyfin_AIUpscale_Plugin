<#
.SYNOPSIS
    Detects local NVIDIA GPU compute capability on Windows and generates a Docker Compose .env
    selecting the matching aiupscale-worker image tier (latest vs. legacy) on port 7865.
#>
param(
    [ValidateRange(1000, 7999)]
    [int]$Port = 7865,
    [string]$MediaDir = ".\media",
    [string]$BindIp = "0.0.0.0",
    [string]$EnvOutput = ".env",
    [switch]$Remote,
    [switch]$StartNow
)

$ErrorActionPreference = "Stop"

$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) {
    throw "nvidia-smi not found. Install an NVIDIA Game Ready / Studio / Datacenter driver first."
}

$gpuLine = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
$parts = $gpuLine -split ","
$gpuName = $parts[0].Trim()
$cc = $parts[1].Trim()
$ccParts = $cc -split "\."
$major = [int]$ccParts[0]
$minor = [int]$ccParts[1]

if ($major -gt 7 -or ($major -eq 7 -and $minor -ge 5)) {
    $tag = "latest"
    $tier = "modern"
} elseif ($major -ge 6) {
    $tag = "legacy"
    $tier = "legacy"
} else {
    throw "Detected GPU '$gpuName' (SM $cc) is below Pascal (SM 6.0) and unsupported."
}

$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$bytes = New-Object byte[] 24
$rng.GetBytes($bytes)
$apiKey = ([System.BitConverter]::ToString($bytes) -replace "-", "").ToLowerInvariant()

$envContent = @"
# Auto-generated for GPU: $gpuName (SM $cc)
AIUPSCALE_IMAGE_TAG=$tag
AIUPSCALE_DOCKERFILE_TIER=$tier
AIUPSCALE_PORT=$Port
AIUPSCALE_API_KEY=$apiKey
AIUPSCALE_BIND_IP=$BindIp
AIUPSCALE_ALLOWED_MEDIA_ROOTS=/media
MEDIA_DIR=$MediaDir
MEDIA_MOUNT_PATH=/media
NVIDIA_VISIBLE_DEVICES=all
"@

Set-Content -Path $EnvOutput -Value $envContent -Encoding UTF8

Write-Host "Detected GPU: $gpuName (SM $cc)" -ForegroundColor Green
Write-Host "Selected Docker worker tier: $tier (tag :$tag)" -ForegroundColor Cyan
Write-Host "Wrote $EnvOutput (port $Port)."
Write-Host ""
if ($Remote) {
    $lanIp = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
        Select-Object -First 1 -ExpandProperty IPAddress)
    if (-not $lanIp) { $lanIp = "<this-host-ip>" }
    Write-Host "Configure Jellyfin Dashboard -> Plugins -> AI Upscale -> Multi-Worker GPU Pool:"
    Write-Host "  Click '+ Add Worker Host':"
    Write-Host "    Worker URL:     http://${lanIp}:$Port"
    Write-Host "    Worker API Key: $apiKey"
} else {
    Write-Host "Configure Jellyfin Dashboard -> Plugins -> AI Upscale:"
    Write-Host "  Worker URL:     http://aiupscale-worker:$Port"
    Write-Host "  Worker API Key: $apiKey"
}

if ($StartNow) {
    $composeFile = if ($Remote) { "..\docker-compose.remote-worker.yml" } else { "..\docker-compose.example.yml" }
    $composePath = Join-Path $PSScriptRoot $composeFile
    docker compose -f $composePath --env-file $EnvOutput up -d
}
