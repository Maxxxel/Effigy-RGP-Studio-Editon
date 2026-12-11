@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Start Effigy with run.bat first. Keep it running during this benchmark.
  pause
  exit /b 1
)
echo Keep Effigy open. This local test uses the bundled barrel image and seed 7.
echo Optional engines are skipped if their models are missing.
.venv\Scripts\python.exe -m tools.gpu_report --probes prep,draft,fast,vecshape,direct3d
set "rc=%errorlevel%"
pause
exit /b %rc%
