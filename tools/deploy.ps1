# Deploy the Immich V100 service (an Immich ML front on :3003) to -Dest as the scheduled task "Immich V100".
# Run as Administrator after build.cmd. Requests it does not answer itself go to -Upstream: the Immich ML that Immich
# already uses (for example the one on the Immich server, http://<host>:3003). Point Immich's machine learning URL at
# this service afterwards.
# -ImmichMl: an Immich ML installation on this machine (it does not need to run); numpy's OpenBLAS is copied from its
# environment (<ImmichMl>\machine-learning\.venv), so OCR crops and face alignment round exactly like Immich.
# Defaults: -Dest $env:IV100_DEST, -ImmichMl $env:IV100_IMMICH_ML, -Upstream $env:IV100_UPSTREAM.
param([string]$Dest = $env:IV100_DEST, [string]$ImmichMl = $env:IV100_IMMICH_ML, [string]$Upstream = $env:IV100_UPSTREAM,
      [int]$Precision = 0, [int]$Workers = 2)
$ErrorActionPreference = 'Stop'
if (-not $Dest) { throw 'deploy.ps1: pass -Dest or set IV100_DEST (service directory)' }
if (-not $ImmichMl) { throw 'deploy.ps1: pass -ImmichMl or set IV100_IMMICH_ML (Immich ML installation)' }
if (-not $Upstream) { throw 'deploy.ps1: pass -Upstream or set IV100_UPSTREAM (the Immich ML to forward to, e.g. http://<immich-server>:3003)' }
$repo = Split-Path -Parent $PSScriptRoot

# stop the running service so its DLLs can be replaced
Stop-ScheduledTask 'Immich V100' -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -like "*$Dest*" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 1
New-Item -ItemType Directory -Force "$Dest\bin", "$Dest\models", "$Dest\logs" | Out-Null
Copy-Item "$repo\build\immich_v100.dll" "$Dest\bin\" -Force
Copy-Item "$repo\third_party\opencv\build\x64\vc16\bin\opencv_world4140.dll" "$Dest\bin\" -Force
Copy-Item "$repo\third_party\cudnn\bin\*.dll" "$Dest\bin\" -Force
# numpy's OpenBLAS (Immich's venv): the crop perspective solve then rounds exactly like Immich's np.linalg.solve
Get-ChildItem "$ImmichMl\machine-learning\.venv\Lib\site-packages\numpy.libs\libscipy_openblas64_*.dll" | Copy-Item -Destination "$Dest\bin\" -Force
Copy-Item "$repo\models\det.json", "$repo\models\det.bin", "$repo\models\rec.json", "$repo\models\rec.bin", "$repo\models\rec_charset.json" "$Dest\models\" -Force
# CLIP visual encoder (tools\export_clip.py) and face models (tools\export_face.py); without them the service forwards
# those requests to Immich ML
foreach ($f in 'clipv.json', 'clipv.bin', 'facedet.json', 'facedet.bin', 'facerec.json', 'facerec.bin') {
  if (-not (Test-Path "$repo\models\$f")) { continue }
  $src = Get-Item "$repo\models\$f"; $dst = Get-Item "$Dest\models\$f" -ErrorAction SilentlyContinue
  if (-not $dst -or $dst.Length -ne $src.Length -or $dst.LastWriteTime -lt $src.LastWriteTime) { Copy-Item $src.FullName "$Dest\models\" -Force }
}
# same cuDNN algorithm choices as the tested build (results then match the CLI bit for bit); JIT cubins skip NVRTC
if (Test-Path "$repo\models\cudnn_algos.txt") { Copy-Item "$repo\models\cudnn_algos.txt" "$Dest\models\" -Force }
if (Test-Path "$repo\models\jit_cache") { Copy-Item "$repo\models\jit_cache" "$Dest\models\" -Recurse -Force }
Copy-Item "$repo\service\app.py", "$repo\service\iv100_color.py" "$Dest\" -Force
if (-not (Test-Path "$Dest\.venv\Scripts\python.exe")) { uv venv --python 3.13 "$Dest\.venv" -q }
uv pip install --python "$Dest\.venv\Scripts\python.exe" -q --link-mode copy fastapi uvicorn httpx python-multipart numpy orjson Pillow==13.0.0 pillow-jxl-plugin==1.3.8
Set-Content -Encoding ASCII "$Dest\start.cmd" @"
@echo off
rem Immich V100 service (Immich ML front on :3003: OCR, CLIP and faces on the V100, the rest proxied) - started by the "Immich V100" scheduled task
set "IV100_PRECISION=$Precision"
set "IV100_WORKERS=$Workers"
set "IV100_UPSTREAM=$Upstream"
cd /d "$Dest"
:run
"$Dest\.venv\Scripts\python.exe" "$Dest\app.py" >> "$Dest\logs\immich-v100.log" 2>&1
ping -n 3 127.0.0.1 >nul
goto run
"@
$action  = New-ScheduledTaskAction -Execute "$Dest\start.cmd" -WorkingDirectory $Dest
$trigger = New-ScheduledTaskTrigger -AtStartup
$princ   = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
$set     = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName 'Immich V100' -Action $action -Trigger $trigger -Principal $princ -Settings $set -Force | Out-Null
Start-ScheduledTask 'Immich V100'
"deployed to $Dest (started)"
