@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Start run.bat once in the extracted Effigy folder.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\connect_codex.py"
set "rc=%errorlevel%"
if /i not "%~1"=="--no-pause" pause
exit /b %rc%
