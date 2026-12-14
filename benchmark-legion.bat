@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Start Effigy with run.bat first. Keep it running during this benchmark.
  pause
  exit /b 1
)
if /i "%~1"=="images" goto images
if /i "%~1"=="quality" goto quality
echo Keep Effigy open. This local test uses the bundled barrel image and seed 7.
echo Optional engines are skipped if their models are missing.
.venv\Scripts\python.exe -m tools.gpu_report --probes prep,draft,fast,vecshape,direct3d
goto finish
:quality
echo Compare Direct3D 1.1 with the original reference and predicted surface normals.
.venv\Scripts\python.exe -m tools.gpu_report --probes prep,fast,normal,direct3d,direct3d-normal --keep
goto finish
:images
echo Keep Effigy open. Krea Q6 RAM, Q6 SSD, optional W4A4 and Z-Image, same prompt and seed.
echo Check the results in the new gpu report asset in History.
.venv\Scripts\python.exe -m tools.gpu_report --probes reference,krea,krea-ssd,krea-w4a4,zimage --keep
:finish
set "rc=%errorlevel%"
pause
exit /b %rc%
