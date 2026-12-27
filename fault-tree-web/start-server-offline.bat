@echo off
rem ============================================================
rem  Fully offline launcher (Windows)
rem  Uses the bundled Python interpreter (no network, no pip install).
rem  Default binds to 127.0.0.1 (safe). For LAN access:
rem      set FTA_HOST=0.0.0.0
rem      set FTA_API_TOKEN=your-token
rem ============================================================
cd /d %~dp0
set FTA_OFFLINE=1
if "%FTA_HOST%"=="" set FTA_HOST=127.0.0.1
if "%FTA_PORT%"=="" set FTA_PORT=8000

if not exist python\python.exe (
    echo [ERROR] Bundled Python not found: python\python.exe
    echo Please use start-server.bat or start-server-prod.bat instead.
    pause
    exit /b 1
)

echo Starting FaultTree-Web offline server on port %FTA_PORT% ...
start "FaultTree-Web-Offline" cmd /k "cd /d %~dp0 && set FTA_OFFLINE=1 && set FTA_HOST=%FTA_HOST% && set FTA_PORT=%FTA_PORT% && python\python.exe server_prod.py"

echo Browser: http://127.0.0.1:%FTA_PORT%
