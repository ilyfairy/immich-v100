# Deploy the Immich V100 service (an Immich ML front on :3003) to -Dest and move Immich ML behind it (127.0.0.1:3004).
# Run as Administrator after build.cmd. -Dest defaults to $env:IV100_DEST, -ImmichMl to $env:IV100_IMMICH_ML.
# -ImmichMl is an Immich ML that runs natively on this Windows machine, laid out like this:
#   <ImmichMl>\start.cmd               sets the environment (one line starts with: set "PYTHONPATH) and starts the
#                                      service (a line containing run.py); the scheduled task -ImmichTask runs it
#   <ImmichMl>\machine-learning\.venv  its Python environment (numpy's OpenBLAS is copied from there)
# The script edits that start.cmd once: IMMICH_HOST / IMMICH_PORT after the PYTHONPATH line, a restart loop around
# the run.py line. With another layout it stops before changing anything; make those two edits by hand then.
param([string]$Dest = $env:IV100_DEST, [string]$ImmichMl = $env:IV100_IMMICH_ML, [string]$ImmichTask = 'Immich ML', [int]$Precision = 0, [int]$Workers = 2)
$ErrorActionPreference = 'Stop'
if (-not $Dest) { throw 'deploy.ps1: pass -Dest or set IV100_DEST (service directory)' }
if (-not $ImmichMl) { throw 'deploy.ps1: pass -ImmichMl or set IV100_IMMICH_ML (Immich ML installation)' }
$repo = Split-Path -Parent $PSScriptRoot

# Immich ML moves to 127.0.0.1:3004 (its start.cmd gets IMMICH_HOST/IMMICH_PORT; idempotent)
$imm = "$ImmichMl\start.cmd"
$t = Get-Content $imm
$launch = $t | Where-Object { $_ -like '*run.py*' } | Select-Object -First 1
if (-not ($t -match 'IMMICH_PORT')) {
  $anchor = $t | Where-Object { $_ -like 'set "PYTHONPATH*' } | Select-Object -First 1
  if (-not $anchor -or -not $launch) { throw ('deploy.ps1: ' + $imm + ' is not laid out as this script expects (see the comment at the top of deploy.ps1): nothing was changed') }
  $i = [array]::IndexOf($t, $anchor)
  $t = $t[0..$i] + "rem Behind the Immich V100 service ($Dest) which owns :3003" + 'set "IMMICH_HOST=127.0.0.1"' + 'set "IMMICH_PORT=3004"' + $t[($i + 1)..($t.Length - 1)]
  Set-Content -Encoding ASCII $imm $t
  Stop-ScheduledTask $ImmichTask -ErrorAction SilentlyContinue
  Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -like "*$ImmichMl*" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Start-ScheduledTask $ImmichTask
}
# Immich ML exits after MACHINE_LEARNING_MODEL_TTL idle seconds to free memory (upstream relies on gunicorn to
# restart the worker); with the single uvicorn process on Windows start.cmd must restart it (idempotent)
$t = Get-Content $imm
if (-not ($t -contains ':run')) {
  $i = [array]::IndexOf($t, $launch)
  if ($i -lt 1) { throw ('deploy.ps1: no line starting run.py in ' + $imm + ' (see the comment at the top of this script)') }
  $t = $t[0..($i - 1)] + 'rem restart loop: the service exits by design after idling (frees VRAM) or on a crash' + ':run' + $t[$i] + 'ping -n 3 127.0.0.1 >nul' + 'goto run'
  Set-Content -Encoding ASCII $imm $t
  if (-not (Get-NetTCPConnection -State Listen -LocalPort 3004 -ErrorAction SilentlyContinue)) { Start-ScheduledTask $ImmichTask }
}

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
Copy-Item "$repo\service\app.py" "$Dest\" -Force
if (-not (Test-Path "$Dest\.venv\Scripts\python.exe")) { uv venv --python 3.13 "$Dest\.venv" -q }
uv pip install --python "$Dest\.venv\Scripts\python.exe" -q --link-mode copy fastapi uvicorn httpx python-multipart numpy orjson
Set-Content -Encoding ASCII "$Dest\start.cmd" @"
@echo off
rem Immich V100 service (Immich ML front on :3003: OCR, CLIP and faces on the V100, the rest proxied) - started by the "Immich V100" scheduled task
set "IV100_PRECISION=$Precision"
set "IV100_WORKERS=$Workers"
set "IV100_UPSTREAM=http://127.0.0.1:3004"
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
