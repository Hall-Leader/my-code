@echo off
rem ============================================================
rem  轴承故障诊断与寿命预测系统 —— 打包脚本（中文注释版 / GBK 编码）
rem ============================================================
rem  ★ 本文件必须保存为 **ANSI/GBK（CP936）** 编码。
rem    cmd.exe 按 OEM 代码页（简体中文 Windows 即 GBK）读取 .bat，
rem    若把 UTF-8 存成 .bat，中文字节会被错误解析，注释里的
rem    ^>nul、^&、^^ 等符号会被当成命令，整个批处理会被自己的注释切碎。
rem    （这就是上一版报一堆 "不是内部或外部命令" 的原因。）
rem
rem  ★ 必须在**普通命令行窗口**运行，不要在受限/沙箱环境里跑：
rem    PyInstaller 的依赖分析要用命名管道与子进程通信，受限环境会直接报
rem    PermissionError: [WinError 5]（见 docs\reproducibility.md 第 5.3 节）。
rem
rem  本文件只有注释和提示文字是中文，**所有命令关键字都是 ASCII**，
rem  因此即使编码不匹配也不会破坏执行逻辑。
rem ============================================================
setlocal
cd /d "%~dp0.."

echo ============================================================
echo  轴承故障诊断与寿命预测系统 —— 打包
echo ============================================================
echo  当前目录: %CD%
echo.

if not exist ".venv-app\Scripts\pyinstaller.exe" (
  echo [错误] .venv-app 里找不到 PyInstaller
  echo.
  echo 先准备构建环境（二选一）：
  echo   uv:  uv venv .venv-app
  echo        uv pip install --python .venv-app\Scripts\python.exe numpy scipy matplotlib PyQt5 onnxruntime pyinstaller python-docx
  echo   pip: pip install numpy scipy matplotlib PyQt5 onnxruntime pyinstaller python-docx
  echo.
  pause
  exit /b 1
)

if not exist "models\cnn1d_multitask.onnx" (
  echo [错误] 缺少模型文件 models\cnn1d_multitask.onnx
  echo.
  echo 先训练并导出模型：
  echo   set PYTHONPATH=src
  echo   .venv\Scripts\python.exe -m bfda.data.build_manifest
  echo   .venv\Scripts\python.exe -m bfda_models.train_multitask --epochs 60 --cv
  echo   .venv\Scripts\python.exe -m bfda_models.train_handcrafted
  echo   .venv\Scripts\python.exe -m bfda_models.export_onnx_multitask
  echo.
  pause
  exit /b 1
)

echo [1/3] 清理旧产物...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

echo [2/3] 调用 PyInstaller（预计 2~5 分钟）...
".venv-app\Scripts\pyinstaller.exe" --noconfirm --distpath dist --workpath build packaging\bfda.spec
if errorlevel 1 (
  echo.
  echo [失败] PyInstaller 返回错误，请看上方输出。
  pause
  exit /b 1
)

echo.
echo [3/3] 压缩 zip...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\BearingFaultDiagnosis\*' -DestinationPath 'dist\app.zip' -Force"
if errorlevel 1 (
  echo [提示] zip 压缩失败，dist 目录已就绪，可手工压缩。
) else (
  echo   已生成 dist\app.zip
)

echo.
echo ============================================================
echo  打包完成
echo    目录: %CD%\dist\BearingFaultDiagnosis
echo    压缩: %CD%\dist\app.zip
echo.
echo  干净机验收（重要）：
echo    1. 把 app.zip 拷到一台**没装过 Python**的 Win10/11
echo    2. 解压到任意目录（不需要管理员权限）
echo    3. 双击 exe，导入一个 .mat 文件，确认出结论
echo ============================================================
pause
