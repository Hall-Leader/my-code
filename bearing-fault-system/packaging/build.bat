@echo off
rem ============================================================
rem  Bearing Fault Diagnosis and RUL Prediction System
rem  Build script -- ASCII ONLY (see NOTE at the bottom)
rem ============================================================
rem  RUN THIS IN A NORMAL COMMAND PROMPT WINDOW.
rem  Do NOT run it inside a restricted/sandboxed environment:
rem  PyInstaller's dependency analysis talks to child processes
rem  over NAMED PIPES, which such environments block with
rem  "PermissionError: [WinError 5]" in isolated\_parent.py.
rem ============================================================
rem  Why this calls build_patched.py instead of pyinstaller.exe:
rem  PyInstaller imports every collected package in one child
rem  process to trace DLL search paths, and it puts Qt bindings
rem  FIRST. PyQt5 and ONNX Runtime cannot coexist in one process,
rem  so the stock command always dies with:
rem     SubprocessDiedError ... importing 'onnxruntime.capi'
rem  build_patched.py removes onnxruntime from that import list
rem  (its native files are collected manually by the spec), which
rem  is the only reliable way to build this project.
rem ============================================================
setlocal
cd /d "%~dp0.."

echo ============================================================
echo  Build: Bearing Fault Diagnosis and RUL Prediction System
echo ============================================================
echo  Working directory: %CD%
echo.

if not exist ".venv-app\Scripts\python.exe" goto :no_venv
if not exist "models\cnn1d_multitask.onnx" goto :no_models
if not exist "packaging\build_patched.py" goto :no_script

echo [1/4] Cleaning previous build output...
set BUILD_RC=0
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo [2/4] Running PyInstaller (expect 1-3 minutes)...
".venv-app\Scripts\python.exe" packaging\build_patched.py
if errorlevel 1 goto :build_failed

echo [3/4] Checking the produced folder...
if not exist "dist\BearingFaultDiagnosis\BearingFaultDiagnosis.exe" goto :no_exe

echo [4/4] Running --selfcheck on the packaged app (this is the real check)...
pushd "dist\BearingFaultDiagnosis"
"BearingFaultDiagnosis.exe" --selfcheck
set SC=%errorlevel%
popd
echo.
if not "%SC%"=="0" goto :selfcheck_failed

echo ============================================================
echo  BUILD OK -- everything passed
echo ============================================================
echo   exe: %CD%\dist\BearingFaultDiagnosis\BearingFaultDiagnosis.exe
echo   report: dist\BearingFaultDiagnosis\selfcheck_report.txt
echo.
echo   To ship it: zip the FOLDER dist\BearingFaultDiagnosis
echo   (not just the exe -- models and DLLs live in _internal\)
echo.
echo   On the target machine (no Python, no admin needed):
echo     1. unzip anywhere
echo     2. BearingFaultDiagnosis.exe --selfcheck   (expect all PASS)
echo     3. double-click BearingFaultDiagnosis.exe
echo     4. drag a .mat file onto the window, then diagnose
goto :done

:no_venv
echo [ERROR] .venv-app\Scripts\python.exe not found.
echo.
echo Prepare the build environment:
echo   uv venv .venv-app
echo   uv pip install --python .venv-app\Scripts\python.exe numpy scipy matplotlib PyQt5 ^
echo       onnxruntime scikit-learn joblib pyinstaller python-docx
echo.
echo NOTE: scikit-learn and joblib are REQUIRED -- the handcrafted-feature
echo       random forest is deserialized with joblib at runtime. Shipping
echo       without them makes every diagnosis fail with
echo       "No module named 'joblib'" and also breaks the waveform and
echo       feature buttons.
goto :done

:no_models
echo [ERROR] Missing model file models\cnn1d_multitask.onnx
echo.
echo Train and export the models first:
echo   set PYTHONPATH=src
echo   .venv\Scripts\python.exe -m bfda.data.build_manifest
echo   .venv\Scripts\python.exe -m bfda_models.train_multitask --epochs 60 --augment48k
echo   .venv\Scripts\python.exe -m bfda_models.train_handcrafted --augment48k
echo   .venv\Scripts\python.exe -m bfda_models.export_onnx_multitask
goto :done

:no_script
echo [ERROR] packaging\build_patched.py not found -- cannot build reliably.
goto :done

:no_exe
set BUILD_RC=1
echo [ERROR] Build reported success but the exe is missing.
dir /b dist
goto :done

:selfcheck_failed
set BUILD_RC=1
echo ============================================================
echo  BUILD PRODUCED AN EXE, BUT --selfcheck FAILED
echo ============================================================
echo   The package is NOT usable yet. Read the failing steps above
echo   and the full report at:
echo     dist\BearingFaultDiagnosis\selfcheck_report.txt
goto :done

:build_failed
echo.
echo [FAILED] Build returned an error, see the output above.
set BUILD_RC=1
goto :done

:done
echo.
echo ============================================================
pause
rem NOTE: returning 0 unconditionally hid real build failures
rem (a broken spec change once "succeeded" while producing no dist/).
exit /b %BUILD_RC%
rem
rem NOTE: this file must stay ASCII-only. cmd.exe reads .bat files
rem using the OEM codepage (GBK on zh-CN Windows), so a UTF-8 file
rem with non-ASCII text gets mangled: comment characters are
rem mis-parsed and the script breaks itself into bogus commands.
rem A Chinese-comment variant is provided as build-zh.bat (CP936).
