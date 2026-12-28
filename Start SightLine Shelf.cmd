@echo off
setlocal
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
if not exist ".venv\Scripts\python.exe" (
  echo Install the Python 3.12 environment described in docs\SHELF_FIELDWORK.md.
  exit /b 1
)
".venv\Scripts\python.exe" -B -m scripts.local_shelf
exit /b %ERRORLEVEL%
