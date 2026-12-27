"""打包入口：**唯一的启动入口**，负责把 ONNX Runtime 预热在 PyQt5 之前。

═══════════════════════════════════════════════════════════════════════════════
★ 两条硬约束，改这个文件前必须先读（都有实测记录，见决策记录 §J1/§J2）
═══════════════════════════════════════════════════════════════════════════════

【约束 1｜运行期 import 顺序】ONNX Runtime 必须先于 PyQt5 载入：
        onnxruntime → PyQt5     ✅
        PyQt5 → onnxruntime     ❌ ImportError: DLL load failed while importing
                                   onnxruntime_pybind11_state（或 access violation）

【约束 2｜构建期顶层不得 import 重型库】**本文件顶层只允许 import 标准库**。
        原因：PyInstaller 的静态分析会顺着入口的顶层 import 把 PyQt5 拉进**分析子进程**，
        而它的 `find_binary_dependencies` 又会去 import 收集到的包；
        一旦这两件事发生在同一个进程里就必然崩溃：
            SubprocessDiedError: Isolated subprocess crashed while importing
            package 'onnxruntime.capi'   （或直接段错误）
        所以重型依赖一律放进 `main()` 函数体内部（运行时才 import），
        并由 spec 的 `hiddenimports` 显式声明给 PyInstaller 收集 ——
        这样"分析期不加载、运行期才加载"，冲突就被绕开了。

【约束 3｜`--selfcheck` 不能依赖 onnxruntime **能**导入】
        自检的用途正是"打印出环境哪里不对"，所以它**必须能在 ORT 缺失/是桩的情况下
        照样跑完并给出结论**。首版把 `import onnxruntime` 放在自检之前，
        结果 ORT 一坏就什么都看不到 —— 自检反而成了第一个牺牲品。
        现在：环境快照（含 ORT 版本）在 `try` 里采集，采集失败也继续往下走。
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
from pathlib import Path


def _base_dir() -> Path:
    """确定软件根目录。packaged 时是 exe 同级或 `_internal`；源码运行时是项目根。"""

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        meipass = getattr(sys, "_MEIPASS", None)
        for cand in (Path(meipass) if meipass else exe_dir, exe_dir / "_internal", exe_dir):
            if (cand / "models").exists():
                return cand
        return exe_dir
    return Path(__file__).resolve().parents[1]


def _candidates(base: Path) -> list[Path]:
    """可能存放 `bfda` 包的位置：打包后资源目录、源码树 src/、软件根。"""

    return [base, base / "src", base / "_internal"]


def main() -> int:
    base = _base_dir()
    os.environ.setdefault("BFDA_HOME", str(base))
    for cand in _candidates(base):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        os.chdir(base)
    except OSError:
        pass

    # `--selfcheck`：**尽量早**处理，且不要求 ORT 可用（见约束 3）。
    # 环境信息在自检内部自己采集（采不到也会如实写进报告）。
    if "--selfcheck" in sys.argv:
        from bfda.selfcheck import run

        return run(to_console=True)

    # ★ 约束 1：先 ONNX Runtime，后 Qt（顺序不可交换）。
    #   写在函数体内以避开构建期的静态分析（约束 2）。
    import onnxruntime as ort

    from bfda.app import main as app_main

    print(f"[bfda] 根目录 {base}")
    print(f"[bfda] ONNX Runtime {ort.__version__}（已先于 Qt 载入）")
    return app_main()


if __name__ == "__main__":
    raise SystemExit(main())
