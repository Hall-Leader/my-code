@echo off
rem ============================================================
rem  Production server launcher (Windows)
rem  Default binds to 127.0.0.1 for safety (review item 1).
rem  To allow LAN access:
rem      set FTA_HOST=0.0.0.0
rem      set FTA_API_TOKEN=your-token
rem  Uses bundled python\python.exe if present, otherwise venv + pip.
rem ============================================================
cd /d %~dp0

if "%FTA_HOST%"=="" set FTA_HOST=127.0.0.1
if "%FTA_PORT%"=="" set FTA_PORT=8000

if exist python\python.exe (
    echo [offline] Using bundled Python ...
    set FTA_OFFLINE=1
    python\python.exe server_prod.py
    pause
    exit /b
)

if not exist venv (
    echo [1/3] Creating virtual environment...
    python -m venv venv
)

call venv\Scripts\activate.bat

echo [2/3] Installing dependencies...
if not exist requirements-lock.txt goto DEPS_FALLBACK
pip install -r requirements-lock.txt
if not errorlevel 1 goto DEPS_OK
:DEPS_FALLBACK
echo Lock file missing or install failed; falling back to requirements.txt ...
pip install -r requirements.txt -r requirements-server.txt
:DEPS_OK

echo [3/3] Starting production server ...
echo Listen: %FTA_HOST%:%FTA_PORT%
python server_prod.py
pause
