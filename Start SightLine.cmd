@echo off
setlocal
cd /d "%~dp0"
set "SIGHTLINE_ENV=development"
set "HOST=127.0.0.1"
set "PORT=8000"
set "SIGHTLINE_JWT_SECRET="
set "SIGHTLINE_WEBHOOK_SECRET="
set "SIGHTLINE_AUDIT=.\audit.jsonl"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up Python 3.12 for SightLine...
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "from importlib.metadata import version; import pathlib; assert all(version(n)==v for n,v in (s.split('==') for s in pathlib.Path('requirements.txt').read_text().splitlines() if '==' in s))" >nul 2>&1
if errorlevel 1 (
  echo Installing the pinned Python packages...
  ".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
  if errorlevel 1 goto failed
)
echo Open http://127.0.0.1:8000 after startup and paste the token below.
echo Keep this terminal open while using SightLine. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -u -m scripts.serve
if errorlevel 1 goto failed
exit /b 0
:failed
echo SightLine could not start. Check the message above and README.md.
pause
exit /b 1
