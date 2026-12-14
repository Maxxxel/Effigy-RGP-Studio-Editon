@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo {"error":"Start run.bat once in the extracted Effigy folder."}
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0mcp\effigy_cli.py" %*
exit /b %errorlevel%
