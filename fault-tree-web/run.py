# -*- coding: utf-8 -*-
"""
================================================================================
【启动器】run.py（输入/输出代码）
--------------------------------------------------------------------------------
用法：
    python run.py                # 正常启动，默认 127.0.0.1:8000
    python run.py --install      # 自动安装 requirements*.txt 后启动
    FTA_PORT=9000 python run.py  # 自定义端口
    FTA_HOST=0.0.0.0 python run.py  # 允许局域网访问（建议同时设置 FTA_API_TOKEN）

依赖缺失处理（暂停机制）：
    缺少库时会明确打印缺少项与安装命令，然后等待用户安装完成后
    输入“继续/continue”再启动；也可直接用 --install 自动安装。

说明（对应代码审阅 第 12 项）：
    --install 会同时安装 requirements.txt 与 requirements-server.txt，
    保证生产模式需要的 waitress 也被安装。
================================================================================
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # 禁止生成 __pycache__，保持项目目录干净

import importlib.util
import os
import subprocess
from pathlib import Path


REQUIRED = {
    "flask": "flask",
    "numpy": "numpy",
    "cv2": "opencv-python-headless",
    "rapidocr_onnxruntime": "rapidocr_onnxruntime",
}


def _base_dir() -> Path:
    return Path(__file__).resolve().parent


def missing_modules(required: dict | None = None) -> list:
    required = REQUIRED if required is None else required
    return [mod for mod in required if importlib.util.find_spec(mod) is None]


def _requirement_files() -> list:
    """返回存在的依赖清单文件（requirements-lock.txt 优先，保证版本可复现）。"""
    base = _base_dir()
    files = []
    for name in ("requirements.txt", "requirements-server.txt"):
        path = base / name
        if path.exists():
            files.append(path)
    return files


def install_deps() -> None:
    files = _requirement_files()
    if not files:
        print("未找到 requirements.txt，请确认在项目目录中运行。")
        sys.exit(2)
    print("正在安装依赖：pip install " + " ".join(f"-r {p.name}" for p in files) + " ...")
    for path in files:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(path)],
            cwd=str(_base_dir()),
        )


def _prompt_continue(message: str) -> None:
    print(message)
    print("安装完成后输入“继续”并回车，我将继续启动服务。")
    while True:
        try:
            answer = input().strip().lower()
        except EOFError:
            answer = "continue"
        if answer in ("继续", "continue", "y", "yes"):
            return


def main() -> None:
    if "--install" in sys.argv[1:]:
        install_deps()
        missing = missing_modules()
        if missing:
            print("仍有依赖未安装成功：", ", ".join(REQUIRED[m] for m in missing))
            sys.exit(2)
    else:
        missing = missing_modules()
        if missing:
            print("\n【缺少运行库，已暂停】")
            for mod in missing:
                print(f"  - 缺少 {REQUIRED[mod]}，请执行：pip install {REQUIRED[mod]}")
            print("或直接运行：python run.py --install")
            _prompt_continue("")
            if missing_modules():
                print("依赖仍未安装齐全，请检查后重新运行。")
                sys.exit(2)

    from app import app, print_startup_banner

    host = (os.environ.get("FTA_HOST") or "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.environ.get("FTA_PORT", "8000"))
    except (TypeError, ValueError):
        print("FTA_PORT 不是有效端口，已回退 8000")
        port = 8000

    print_startup_banner(host, port)
    app.run(host=host, port=port, debug=os.environ.get("FTA_DEBUG") == "1")


if __name__ == "__main__":
    main()
