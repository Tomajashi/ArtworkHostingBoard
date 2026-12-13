<#
.SYNOPSIS
    Start the board once the NAS is reachable (for Windows log-on / Docker Desktop).

.DESCRIPTION
    Docker mounts the SMB/NFS library when a container starts. If Windows (and Docker
    Desktop) comes up before the NAS, that mount fails ("operation now in progress") and
    Docker does not try again, so the board stays down until someone runs
    `docker compose up -d`. This script waits for Docker and for the NAS, then does that.

    Run it by hand, or register it to run at log-on:
        powershell -ExecutionPolicy Bypass -File scripts\install-autostart.ps1

.PARAMETER WaitMinutes
    How long to wait for Docker and the NAS before giving up (default 30).
#>
param([int]$WaitMinutes = 30)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$Log = Join-Path $env:TEMP "artwork-board-start.log"
function Say([string]$text) { $line = "$(Get-Date -Format s)  $text"; Write-Host $line; Add-Content -LiteralPath $Log -Value $line }

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    foreach ($dir in @("$env:ProgramFiles\Docker\Docker\resources\bin",
                       "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin")) {
        if (Test-Path -LiteralPath (Join-Path $dir "docker.exe")) { $env:Path = "$dir;$env:Path"; break }
    }
}

# the NAS address from .env (only NAS_HOST is read; nothing else is printed)
$envFile = Join-Path $Root ".env"
$envRaw = if (Test-Path -LiteralPath $envFile) { Get-Content -LiteralPath $envFile -Raw -Encoding UTF8 } else { "" }
$nas = ""
if ($envRaw -match '(?m)^\s*NAS_HOST=[ \t]*([^\r\n#]+)') { $nas = $Matches[1].Trim().Trim("'", '"') }
$managed = $envRaw -match '(?m)^\s*COMPOSE_FILE\s*=.*docker-compose\.managed\.yml'
$deadline = (Get-Date).AddMinutes($WaitMinutes)

Say "waiting for Docker"
while ($true) {
    $ErrorActionPreference = "Continue"
    & docker info --format "{{.ServerVersion}}" *> $null
    $dockerOk = $LASTEXITCODE -eq 0
    $ErrorActionPreference = "Stop"
    if ($dockerOk) { break }
    if ((Get-Date) -gt $deadline) { Say "Docker did not start within $WaitMinutes minutes"; exit 1 }
    Start-Sleep -Seconds 10
}

if ($nas -and -not $managed) {
    $port = 445
    if ($envRaw -match '(?m)^\s*COMPOSE_FILE\s*=.*docker-compose\.nfs\.yml') { $port = 2049 }
    Say "waiting for the NAS ($nas, port $port)"
    while (-not (Test-NetConnection $nas -Port $port -WarningAction SilentlyContinue).TcpTestSucceeded) {
        if ((Get-Date) -gt $deadline) { Say "the NAS did not answer within $WaitMinutes minutes"; exit 1 }
        Start-Sleep -Seconds 15
    }
    Start-Sleep -Seconds 20  # the share is served a little after the port opens
}

for ($attempt = 1; $attempt -le 5; $attempt++) {
    Say "docker compose up (attempt $attempt)"
    $ErrorActionPreference = "Continue"
    & docker compose up -d --wait *>> $Log
    $upOk = $LASTEXITCODE -eq 0
    $ErrorActionPreference = "Stop"
    if ($upOk) { Say "the board is running"; exit 0 }
    Start-Sleep -Seconds 30
}
Say "could not start the board; see $Log"
exit 1
