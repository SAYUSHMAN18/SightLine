@echo off
setlocal
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -B -c "import av, psycopg" >nul 2>&1
if errorlevel 1 goto missing
".venv\Scripts\python.exe" -B -m scripts.local_creative
if errorlevel 1 pause
exit /b %ERRORLEVEL%
:missing
echo Install the Creative QA requirements listed in docs\CREATIVE_QA.md.
pause
exit /b 1
