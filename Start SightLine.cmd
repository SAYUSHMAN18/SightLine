@echo off
setlocal
cd /d "%~dp0"
set "SIGHTLINE_ENV=development"
set "HOST=127.0.0.1"
set "PORT=8000"
set "SIGHTLINE_JWT_SECRET="
set "SIGHTLINE_WEBHOOK_SECRET="
set "SIGHTLINE_AUDIT=.\audit.jsonl"
set "SIGHTLINE_OPENVINO_DEVICE=CPU"
if not defined SIGHTLINE_MODEL_CACHE if exist "D:\SightLine-2.2\ov-cache\" set "SIGHTLINE_MODEL_CACHE=D:\SightLine-2.2\ov-cache"
if /i "%~1"=="--basic" set "SIGHTLINE_IRIS=0"
set "SIGHTLINE_SCENE_DIR="
set "SIGHTLINE_ENABLE_VIDEO_BATCH=0"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist ".venv\Scripts\python.exe" (
  echo Setting up Python 3.12 for SightLine...
  if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    "%LocalAppData%\Programs\Python\Python312\python.exe" -m venv .venv
  ) else (
    py -3.12 -m venv .venv
  )
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "from importlib.metadata import version; import pathlib; assert all(version(n)==v for n,v in (s.split('==') for s in pathlib.Path('requirements.txt').read_text().splitlines() if '==' in s))" >nul 2>&1
if errorlevel 1 (
  echo Installing the pinned Python packages...
  ".venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
  if errorlevel 1 goto failed
)
if /i "%~1"=="--check" (
  ".venv\Scripts\python.exe" -u -m scripts.check_cpu
  if errorlevel 1 exit /b 1
  exit /b 0
)
echo SightLine CPU - live direction and screen calibration
if "%SIGHTLINE_IRIS%"=="0" echo Basic mode - eye detail is disabled.
echo Open http://127.0.0.1:8000 after startup and paste the token below.
echo Keep this terminal open while using SightLine. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -u -m scripts.serve
if errorlevel 1 goto failed
exit /b 0
:failed
echo SightLine could not start. Check the message above and README.md.
echo For low memory, try "Start SightLine.cmd" --basic
if /i "%~1"=="--check" exit /b 1
pause
exit /b 1
