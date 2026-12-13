@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Start Effigy with run.bat first. Keep it running during this benchmark.
  pause
  exit /b 1
)
if /i "%~1"=="images" goto images
echo Keep Effigy open. This local test uses the bundled barrel image and seed 7.
echo Optional engines are skipped if their models are missing.
.venv\Scripts\python.exe -m tools.gpu_report --probes prep,draft,fast,vecshape,direct3d
goto finish
:images
echo Keep Effigy open. Krea RAM, Krea SSD and optional Z-Image, same prompt and seed.
echo Check the results in the new gpu report asset in History.
.venv\Scripts\python.exe -m tools.gpu_report --probes reference,krea,krea-ssd,zimage --keep
:finish
set "rc=%errorlevel%"
pause
exit /b %rc%
