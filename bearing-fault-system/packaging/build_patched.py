"""构建包装：让 PyInstaller **不要**在依赖分析里 import onnxruntime。

═══════════════════════════════════════════════════════════════════════════════
为什么需要它（这是本项目打包路上最硬的一颗钉子）
═══════════════════════════════════════════════════════════════════════════════
PyInstaller 在 Windows 上有一段"为了追踪 DLL 搜索路径"，会**把所有收集到的包
逐个 import 一遍**（`find_binary_dependencies` → `import_library`）。
而它还会**故意把 Qt 绑定排到最前面**：

    _QT_BINDINGS = ('PySide2', 'PyQt5', 'PySide6', 'PyQt6')
    import_packages = qt_packages + other_packages      # PyQt5 先，onnxruntime 后

这个设计对多数项目是对的（防止 matplotlib 之类自动挑错绑定），
但本项目**必然崩** —— Qt 与 ONNX Runtime 不能共存于同一进程：

    PyQt5 → onnxruntime    ❌ DLL load failed while importing onnxruntime_pybind11_state
                              （或直接 0xC0000005 段错误）

症状：
    SubprocessDiedError: Isolated subprocess crashed while importing package 'onnxruntime.capi'!
    Package import list: ['PyQt5', ..., 'onnxruntime.capi', ...]

**为什么可以安全跳过 import onnxruntime**：
我们本来就不需要它来发现依赖 —— spec 里已经用 `find_spec` 手动收集了它的全部原生文件
（`onnxruntime.dll` / `onnxruntime_providers_shared.dll` / `onnxruntime_pybind11_state.pyd`）。
把它移进 PyInstaller 自己的 `suppressed_imports` 名单（该名单的机制是
`sys.modules[name] = None`，使其 import 直接失败但不加载 DLL），
分析就能完整跑完，而成品里仍带真库。

用法（**普通命令行窗口**）：
    .venv-app\\Scripts\\python.exe packaging\\build_patched.py
或直接双击 `packaging\\build.bat`（已改为调用本脚本）。
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 分析期**不要 import** 的包：它们的原生依赖已由 spec 手动收集
SKIP_IMPORT = ("onnxruntime",)


def patch_find_binary_dependencies() -> None:
    """把 `SKIP_IMPORT` 里的包从"分析期 import 列表"挪到"压制列表"。"""

    from PyInstaller.building import build_main

    original = build_main.find_binary_dependencies

    def patched(binaries, import_packages, symlink_suppression_patterns):
        keep = [p for p in import_packages
                if not any(p == s or p.startswith(s + ".") for s in SKIP_IMPORT)]
        dropped = sorted(set(import_packages) - set(keep))
        if dropped:
            print(f"[build_patched] 分析期不 import：{dropped}")
            print(f"[build_patched]   （它们的原生文件已由 spec 手动收集，"
                  f"跳过 import 不影响成品）")
        return original(binaries, keep, symlink_suppression_patterns)

    build_main.find_binary_dependencies = patched


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    patch_find_binary_dependencies()
    print("[build_patched] 已应用补丁：分析期跳过 onnxruntime 的 import")

    spec = ROOT / "packaging" / "bfda.spec"
    if not spec.exists():
        print(f"!! 找不到 spec：{spec}")
        return 1

    from PyInstaller.__main__ import run

    # 允许把产物构建到独立目录：当前版本正在运行时，dist/ 里的 DLL 被占用，
    # 原地清理会 PermissionError；用 BFDA_DIST_DIR 可并行出一个新包，稍后切换。
    dist_root = Path(os.environ.get("BFDA_DIST_DIR") or (ROOT / "dist"))
    work_root = Path(os.environ.get("BFDA_WORK_DIR") or (ROOT / "build"))
    args = ["--noconfirm", "--clean",
            "--distpath", str(dist_root),
            "--workpath", str(work_root),
            str(spec)]
    try:
        run(args)
    except SystemExit as exc:                    # PyInstaller 用 SystemExit 结束
        return int(exc.code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
