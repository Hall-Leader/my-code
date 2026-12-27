@echo off
rem ============================================================
rem  One-click launcher for Fault Tree Web
rem  1. Start Python backend in a separate console window
rem  2. Poll http://127.0.0.1:<port>/api/health until ready
rem  3. Open browser after backend is ready
rem  Default binds to 127.0.0.1 (safe). For LAN access:
rem      set FTA_HOST=0.0.0.0
rem      set FTA_API_TOKEN=your-token
rem ============================================================
cd /d %~dp0

if "%FTA_HOST%"=="" set FTA_HOST=127.0.0.1
if "%FTA_PORT%"=="" set FTA_PORT=8000

set "PYCMD=python"
if exist python\python.exe (
    set "PYCMD=python\python.exe"
    set FTA_OFFLINE=1
) else (
    where py >nul 2>nul
    if not errorlevel 1 set "PYCMD=py"
    where %PYCMD% >nul 2>nul
    if errorlevel 1 (
        echo [ERROR] Python not found.
        echo Please install Python 3.10+ and check "Add Python to PATH".
        pause
        exit /b 1
    )
)

echo Starting backend service on port %FTA_PORT% ...
start "FaultTree-Web-Server" cmd /k "cd /d %~dp0 && set FTA_HOST=%FTA_HOST% && set FTA_PORT=%FTA_PORT% && %PYCMD% run.py"

set "TRIES=0"
:WAIT_SERVER
set /a TRIES+=1
if %TRIES% gtr 45 goto SERVER_FAIL
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://127.0.0.1:%FTA_PORT%/api/health'; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>nul
if errorlevel 1 (
    timeout /t 1 /nobreak >nul
    goto WAIT_SERVER
)

echo Backend is ready. Opening browser...
start "" "http://127.0.0.1:%FTA_PORT%"
exit /b 0

:SERVER_FAIL
echo.
echo [ERROR] Cannot connect to backend within 45 seconds.
echo Please check the "FaultTree-Web-Server" console window.
echo If dependencies are missing, run: python run.py --install
echo Or start manually with: python app.py
pause
exit /b 1
