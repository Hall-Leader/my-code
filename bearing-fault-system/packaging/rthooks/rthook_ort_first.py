"""PyInstaller 运行时钩子：**在任何其它 import 之前先把 ONNX Runtime 载入**。

为什么需要它（实测，见决策记录 §J2）：
    同一进程里 import 顺序决定成败 ——

        onnxruntime → PyQt5     ✅ 正常，推理可跑
        PyQt5 → onnxruntime     ❌ ImportError: DLL load failed while importing
                                   onnxruntime_pybind11_state（或直接 access violation）

    这是 Windows 上 Qt 与 ONNX Runtime 的 DLL 初始化顺序冲突。
    打包后的可执行文件里 Qt 会被 bootloader 尽早拉起，所以必须在
    **runtime hook** 这一层强制把 ORT 先载入；仅靠业务代码里的 import 顺序不够。

    构建期也有同一问题（PyInstaller 的隔离分析进程先 import PyQt5 就会崩），
    因此 spec 里 PyQt5 走 collect_* 旁路收集，不参与依赖分析。
"""

import sys

try:
    import onnxruntime  # noqa: F401

    if hasattr(sys, "stderr") and sys.stderr is not None:
        pass  # 静默成功即可，避免在无控制台的 windowed 模式下写句柄出错
except Exception:  # noqa: BLE001  兜底：钩子失败不应让程序起不来
    pass
