@echo off
setlocal
cd /d "%~dp0"
if exist uv.exe (
  set "PATH=%~dp0;%PATH%"
  set "UV_PYTHON_INSTALL_DIR=%~dp0python"
  set "UV_CACHE_DIR=%~dp0cache"
  set "UV_PYTHON_PREFERENCE=only-managed"
)
where uv >nul 2>nul || (echo Install uv from https://docs.astral.sh/uv/ first. & goto failed)
if not exist .venv-direct3d\Scripts\python.exe (
  uv venv --no-project --python 3.13 .venv-direct3d || goto failed
)
.venv-direct3d\Scripts\python.exe -m tools.install_direct3d %* || goto failed
echo Ready. Restart Effigy to use the installed engines.
exit /b 0
:failed
echo Setup did not finish. See the error above.
if "%~1"=="" pause
exit /b 1
