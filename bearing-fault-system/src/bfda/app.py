"""软件入口：**先加载 ONNX Runtime，再加载 PyQt5**（顺序不可交换）。

为什么必须这样（实测，不是猜测）：
    同一进程里 `import` 顺序决定了成败：

        onnxruntime → PyQt5    ✅ 正常（推断也能跑）
        PyQt5 → onnxruntime    ❌ ImportError: DLL load failed while importing
                                  onnxruntime_pybind11_state
                                （或直接 access violation 崩溃）

    这是 Qt 与 ONNX Runtime 在 Windows 上的 DLL 初始化顺序冲突。
    所以在**任何** PyQt5 之前的 import 之前，本模块先把 onnxruntime 拉进来。
    `bfda.gui.main_window` 顶部也留了提示 —— 不要为了"整理导入顺序"把这两行挪位。

用法：
    python -m bfda.app                      正常运行
    python -m bfda.selfcheck                不开界面，只跑推理自检
"""

from __future__ import annotations

import sys


def preload_native() -> str:
    """在加载 Qt 之前先把 ONNX Runtime 载入。返回版本号（便于日志确认顺序生效）。"""

    import onnxruntime as ort

    return ort.__version__


def main(argv: list[str] | None = None) -> int:
    ort_version = preload_native()
    from .gui.main_window import build_app

    argv = argv if argv is not None else sys.argv
    app, win = build_app(argv)
    win.statusBar().showMessage(
        f"就绪　|　推理后端 ONNX Runtime {ort_version}　|　模型按需加载", 8000)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
