<#
.SYNOPSIS
    Run scripts\start-board.ps1 at every log-on (Windows Task Scheduler, current user).

.DESCRIPTION
    Creates the task "Artwork Hosting Board - start" for the current user only, one minute
    after log-on, so Docker Desktop has started. Remove it with -Remove.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install-autostart.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install-autostart.ps1 -Remove
#>
param([switch]$Remove)

$ErrorActionPreference = "Stop"
$Name = "Artwork Hosting Board - start"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false
    Write-Host "Removed the task '$Name'."
    exit 0
}
$script = Join-Path $PSScriptRoot "start-board.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$trigger.Delay = "PT1M"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $Name -Action $action -Trigger $trigger -Settings $settings `
    -Description "Starts the Artwork Hosting Board containers once Docker Desktop and the NAS are up." `
    -Force | Out-Null
Write-Host "Installed: '$Name' runs at log-on (log: $env:TEMP\artwork-board-start.log)."
