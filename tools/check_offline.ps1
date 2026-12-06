# M7-2 check, Windows: start icecore with the real start script into an install folder that is already set up, then for
# -Seconds sample Windows' own TCP connection table for the start script's whole process tree (cmd, uv, Python, the
# helper, llama.cpp's programs) and list every connection to an address that isn't this PC. Run the pages (or a driver
# against the helper's API) meanwhile. Independent of the helper's own connection log, which it is compared with.
#
#   pwsh -File tools/check_offline.ps1 -InstallDir <folder> -Port 8793 -Seconds 150 -Out result.json
param([string]$InstallDir, [int]$Port = 8793, [int]$Seconds = 150, [string]$Out = "offline-check.json")
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$env:ICECORE_HOME = (Resolve-Path $InstallDir).Path
$env:ICECORE_SOURCE = $repo
$env:ICECORE_NO_BROWSER = "1"
$env:ICECORE_NO_PAUSE = "1"
$env:ICECORE_NO_SHORTCUT = "1"
$env:ICECORE_PORT = "$Port"
$root = Start-Process -FilePath "cmd.exe" -ArgumentList "/d", "/c", "`"$(Join-Path $repo 'icecore-windows.bat')`"" -WorkingDirectory $repo -PassThru -WindowStyle Hidden

function Get-Tree([int]$rootId) {
    $all = Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, Name
    $ids = @($rootId); $grew = $true
    while ($grew) {
        $grew = $false
        foreach ($p in $all) { if ($ids -contains $p.ParentProcessId -and -not ($ids -contains $p.ProcessId)) { $ids += $p.ProcessId; $grew = $true } }
    }
    return $all | Where-Object { $ids -contains $_.ProcessId }
}

$local = @("127.0.0.1", "::1", "0.0.0.0", "::")
$seen = @{}; $outside = @(); $samples = 0; $allConn = 0
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    $tree = Get-Tree $root.Id
    foreach ($p in $tree) { $seen["$($p.ProcessId)"] = $p.Name }
    $ids = @($tree | ForEach-Object { $_.ProcessId })
    $conns = Get-NetTCPConnection -ErrorAction SilentlyContinue | Where-Object { $ids -contains $_.OwningProcess }
    foreach ($c in $conns) {
        $allConn++
        if (-not ($local -contains $c.RemoteAddress)) {
            $outside += [pscustomobject]@{ time = (Get-Date -Format "HH:mm:ss"); pid = $c.OwningProcess; name = $seen["$($c.OwningProcess)"];
                remote = "$($c.RemoteAddress):$($c.RemotePort)"; state = "$($c.State)" }
        }
    }
    $samples++
    Start-Sleep -Milliseconds 250
}
$tree = Get-Tree $root.Id
foreach ($p in ($tree | Sort-Object ProcessId -Descending)) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
$res = [pscustomobject]@{ started = $root.StartTime.ToString("yyyy-MM-dd HH:mm:ss"); seconds = $Seconds; samples = $samples;
    processes_seen = ($seen.GetEnumerator() | ForEach-Object { "$($_.Value) ($($_.Key))" } | Sort-Object);
    connection_rows_seen = $allConn; outside_this_pc = $outside }
$res | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 $Out
if ($seen.Count -lt 3) { "the start script did not come up (processes seen: $($seen.Count)): this run proves nothing"; exit 1 }
"samples $samples, processes $($seen.Count), connection rows $allConn, to other computers: $($outside.Count)"
