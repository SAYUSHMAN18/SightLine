@echo off
setlocal
cd /d "%~dp0"
if not defined SIGHTLINE_HOME set "SIGHTLINE_HOME=D:\SightLine-2.2"
set "PY=%SIGHTLINE_HOME%\runtime\Scripts\python.exe"
set "SIGHTLINE_ENV=development"
set "HOST=127.0.0.1"
set "PORT=8010"
set "SIGHTLINE_JWT_SECRET="
set "SIGHTLINE_WEBHOOK_SECRET="
set "SIGHTLINE_TLS_KEY="
set "SIGHTLINE_TLS_CERT="
set "SIGHTLINE_CLIENT_CA="
set "SIGHTLINE_AUDIT=.\scene-audit.jsonl"
set "SIGHTLINE_SCENE_DIR=%SIGHTLINE_HOME%\models"
set "SIGHTLINE_SCENE_EYE=intel"
set "SIGHTLINE_ENABLE_VIDEO_BATCH=1"
set "SIGHTLINE_OPENVINO_MODEL_DIR=%CD%\models\openvino"
set "SIGHTLINE_OPENVINO_DEVICE=CPU"
set "SIGHTLINE_MODEL_CACHE=%SIGHTLINE_HOME%\ov-cache"
set "OMP_NUM_THREADS=3"
set "HF_HOME=%SIGHTLINE_HOME%\hf"
set "TORCH_HOME=%SIGHTLINE_HOME%\torch"
set "HF_HUB_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist "%PY%" goto missing
if /i "%~1"=="--check" (
  "%PY%" -u -m scripts.check_scene
  if errorlevel 1 exit /b 1
  exit /b 0
)
echo SightLine scene evaluation - consenting adults only. CPU startup may take several minutes.
echo Open http://127.0.0.1:8010 after startup and paste the one-hour admin token.
echo Keep this window open during use. Press Ctrl+C to stop.
"%PY%" -u -m scripts.serve
if errorlevel 1 goto failed
exit /b 0
:missing
echo Missing scene environment at "%SIGHTLINE_HOME%". See README.md for setup.
:failed
echo Startup failed. Check the messages above.
pause
exit /b 1
