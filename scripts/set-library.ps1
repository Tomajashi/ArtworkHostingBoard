<#
.SYNOPSIS
    Apply the library location chosen in the web UI (Settings -> Library).

.DESCRIPTION
    Docker, not the board, mounts the library share, so a new share address is applied
    here, on the PC that runs Docker:

      1. reads the pending change from the running app (`board library-target`)
      2. test-mounts the new share with Docker and lists it; stops if that fails
      3. updates .env (old file kept as .env.bak) and recreates the library mount

    Nothing changes unless the test mount works. Passwords never pass through the web UI:
    the current SMB_PASSWORD in .env is used, or -AskPassword prompts for a new one.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\set-library.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\set-library.ps1 -AskPassword
#>
param(
    [switch]$AskPassword,  # prompt for a new SMB password (saved to .env)
    [switch]$Yes           # apply without asking for confirmation
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$EnvFile = Join-Path $Root ".env"
if (-not (Test-Path -LiteralPath $EnvFile)) { throw ".env not found in $Root" }

# Docker Desktop does not always put docker.exe on PATH for every shell.
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    foreach ($dir in @("$env:ProgramFiles\Docker\Docker\resources\bin",
                       "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin")) {
        if (Test-Path -LiteralPath (Join-Path $dir "docker.exe")) { $env:Path = "$dir;$env:Path"; break }
    }
}

function Invoke-Docker {
    $out = & docker @args
    if ($LASTEXITCODE -ne 0) {
        $safe = ($args -join ' ') -replace 'password=[^,\s]+', 'password=***'
        throw "docker $safe failed"
    }
    return $out
}

function ConvertFrom-EnvValue([string]$value) {
    $v = $value.Trim()
    if ($v.Length -ge 2 -and (($v[0] -eq "'" -and $v[-1] -eq "'") -or ($v[0] -eq '"' -and $v[-1] -eq '"'))) {
        return $v.Substring(1, $v.Length - 2)
    }
    return $v
}

function ConvertTo-EnvValue([string]$value) {
    if ($value -match '^[A-Za-z0-9._/:@+-]*$') { return $value }
    if ($value.Contains("'")) { throw "a value contains a single quote; edit .env by hand" }
    return "'$value'"  # literal in compose: spaces, $ and # are kept as typed
}

$EnvLines = [System.Collections.Generic.List[string]](Get-Content -LiteralPath $EnvFile -Encoding UTF8)

function Get-EnvValue([string]$name) {
    $found = ""
    foreach ($line in $EnvLines) {
        if ($line -match "^\s*$name\s*=(.*)$") { $found = ConvertFrom-EnvValue $Matches[1] }
    }
    return $found
}

function Set-EnvValue([string]$name, [string]$value) {
    $text = "$name=$(ConvertTo-EnvValue $value)"
    for ($i = 0; $i -lt $EnvLines.Count; $i++) {
        if ($EnvLines[$i] -match "^\s*$name\s*=") { $EnvLines[$i] = $text; return }
    }
    $EnvLines.Add($text)
}

# 1. what the web UI asked for
$allowedKeys = @(
    "LIBRARY_SOURCE", "LIBRARY_HOST_PATH", "LIBRARY_MODE", "NAS_HOST",
    "SMB_SHARE", "SMB_VERSION", "SMB_USERNAME", "SMB_PASSWORD",
    "NFS_EXPORT", "NFS_VERSION", "LIBRARY_CLIENT_PATH"
)
$lines = & docker compose exec -T app board library-target
if ($LASTEXITCODE -ne 0) { throw "could not reach the app container; is the board running (docker compose ps)?" }
$target = [ordered]@{}
foreach ($line in $lines) {
    if ($line -match '^([A-Z_]+)=(.*)$') {
        $k = $Matches[1]; $v = $Matches[2]
        if ($allowedKeys -notcontains $k) { throw "unexpected key from app: $k" }
        if ($v -match '[\x00-\x1f\x7f]') { throw "$k contains control characters" }
        $target[$k] = $v
    }
}
if ($target.Count -eq 0) {
    Write-Host "No pending library change. Choose one in the web UI: Settings -> Library."
    exit 0
}
$source = $target["LIBRARY_SOURCE"]
$target.Remove("LIBRARY_SOURCE")
if (@("bind", "smb", "nfs") -notcontains $source) { throw "unsupported LIBRARY_SOURCE: $source" }
function Get-Wanted([string]$name) { if ($target.Contains($name)) { return $target[$name] } return (Get-EnvValue $name) }

if ($AskPassword) {
    $secure = Read-Host "SMB password for $(Get-Wanted 'SMB_USERNAME')@$(Get-Wanted 'NAS_HOST')" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { $target["SMB_PASSWORD"] = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}

Write-Host "Library change ($source):"
foreach ($key in $target.Keys) {
    if ($key -eq "SMB_PASSWORD") { Write-Host ("  {0,-18} (new password)" -f $key); continue }
    Write-Host ("  {0,-18} {1}  ->  {2}" -f $key, (Get-EnvValue $key), $target[$key])
}

# 2. test-mount the new location before touching anything
$cid = ((Invoke-Docker compose ps -q app) | Select-Object -First 1)
if (-not $cid) { throw "the app container is not running" }
$cid = $cid.Trim()
$image = (Invoke-Docker inspect --format "{{.Config.Image}}" $cid).Trim()
$libraryVolume = (Invoke-Docker inspect --format '{{range .Mounts}}{{if eq .Destination "/library"}}{{.Name}}{{end}}{{end}}' $cid).Trim()

$hostName = Get-Wanted "NAS_HOST"
switch ($source) {
    "bind" {
        $folder = Get-Wanted "LIBRARY_HOST_PATH"
        $full = if ([IO.Path]::IsPathRooted($folder)) { $folder } else { Join-Path $Root $folder }
        if (-not (Test-Path -LiteralPath $full -PathType Container)) { throw "folder not found: $full" }
        $count = @(Get-ChildItem -LiteralPath $full -Force | Select-Object -First 1000).Count
    }
    { $_ -in @("smb", "nfs") } {
        if ($hostName -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$' -and $hostName -notmatch '^\[?[0-9A-Fa-f:]+\]?$') {
            throw "invalid NAS_HOST: $hostName"
        }
        $rawMode = Get-Wanted "LIBRARY_MODE"
        if ($rawMode -notin @("rw", "ro")) { throw "invalid LIBRARY_MODE: $rawMode" }
        $probe = "artwork-board-probe-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
        if ($source -eq "smb") {
            $password = Get-Wanted "SMB_PASSWORD"
            $share = Get-Wanted "SMB_SHARE"
            $user = Get-Wanted "SMB_USERNAME"
            $ver = Get-Wanted "SMB_VERSION"
            if ("$password$user$share$ver".Contains(",")) { throw "SMB fields cannot contain a comma" }
            $opts = "addr=$hostName,username=$user,password=$password,vers=$ver,$rawMode,iocharset=utf8,noserverino"
            Invoke-Docker volume create --driver local --opt type=cifs --opt "device=//$hostName/$share" --opt "o=$opts" $probe | Out-Null
        } else {
            $export = Get-Wanted "NFS_EXPORT"
            $ver = Get-Wanted "NFS_VERSION"
            if ("$export$ver".Contains(",")) { throw "NFS fields cannot contain a comma" }
            $opts = "addr=$hostName,nfsvers=$ver,$rawMode,soft,timeo=150,retrans=3"
            Invoke-Docker volume create --driver local --opt type=nfs --opt "device=:$export" --opt "o=$opts" $probe | Out-Null
        }
        try {
            Write-Host "Test-mounting the new location..."
            $prevPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try { $listing = & docker run --rm --entrypoint ls -v "${probe}:/probe:ro" $image -A /probe } finally { $ErrorActionPreference = $prevPref }
            if ($LASTEXITCODE -ne 0) { throw "Docker could not mount the new location (wrong address, share, user or password?). Nothing was changed." }
            $count = @($listing).Count
        } finally {
            try { & docker volume rm $probe | Out-Null } catch { Write-Warning "could not remove test volume $probe" }
        }
    }
    default { throw "unsupported LIBRARY_SOURCE: $source" }
}
Write-Host "OK: the new location is reachable ($count entries at the top level)."
if ($count -eq 0) { Write-Warning "It is empty. Check the folder path before applying." }

if (-not $Yes) {
    $answer = Read-Host "Apply it and restart the board? (y/N)"
    if ($answer -notmatch '^(y|yes)$') { Write-Host "Cancelled; nothing changed."; exit 1 }
}

# 3. write .env and recreate the mount (Docker caches volume options, so drop the volume)
Copy-Item -LiteralPath $EnvFile -Destination (Join-Path $Root ".env.bak") -Force
foreach ($key in $target.Keys) { Set-EnvValue $key $target[$key] }
[IO.File]::WriteAllLines($EnvFile, $EnvLines, (New-Object Text.UTF8Encoding $false))
Write-Host "Updated .env (previous version: .env.bak)."

Invoke-Docker compose down | Out-Null
if ($source -ne "bind" -and $libraryVolume) { Invoke-Docker volume rm $libraryVolume | Out-Null }
Invoke-Docker compose up -d --wait | Out-Null
Invoke-Docker compose exec -T app board library-target --clear | Out-Null

Write-Host ""
Write-Host "Done: the board now reads $source library at $(if ($source -eq 'bind') { Get-Wanted 'LIBRARY_HOST_PATH' } else { $hostName })."
Write-Host "New files are picked up by the next scan (Processing -> Scan library now)."
Write-Host "Artwork that is no longer under the library shows as missing once a scan confirms it;"
Write-Host "see docs/DOCKER_SETUP.md, 'Changing the library location'."
