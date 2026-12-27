"""在**无命名管道**的环境里驱动 PyInstaller 构建（仅供本机验证用，不属于交付物）。

背景：PyInstaller 6.x 的依赖分析通过 `PyInstaller.isolated` 用**命名管道**与子进程通信，
受限环境（DSH 沙箱）里 `create_pipe` 直接报 `PermissionError [WinError 5]`，
于是打包必须在普通命令行窗口跑（见 docs/reproducibility.md 5.3）。

本脚本的用途：**让自动化环境也能跑一次完整构建**，以便在交付前自己验证
"打出来的包真的能用"，而不是每次都让用户重建、再来回试。
做法是把 `PyInstaller.isolated` 的子进程调用**替换成进程内直接调用**
（牺牲一点隔离性，换来可构建）。

⚠️ 这不是官方支持的做法，**只在验证时使用**；正式打包仍请用 `packaging/build.bat`。

用法：
    set PYTHONPATH=src
    .venv-app\\Scripts\\python.exe packaging\\build_inproc.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def patch_isolation() -> None:
    """把 isolated 的子进程调用改成进程内调用。"""

    from PyInstaller import isolated
    from PyInstaller.isolated import _parent

    class InProcPython:
        """替身：`with Python() as py:` 之后 `py.call(func, *args, **kw)` 直接本地执行。"""

        def __enter__(self):
            return self

        def __exit__(self, *exc):                                  # noqa: ANN002
            return False

        @staticmethod
        def call(func, *args, **kwargs):                           # noqa: ANN001
            # 子进程里 stdout/stderr 是被重定向的；这里照做，避免污染构建日志
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                return func(*args, **kwargs)

    _parent.Python = InProcPython                                 # type: ignore[assignment]
    isolated.Python = InProcPython                                # type: ignore[assignment]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    patch_isolation()
    print("[build_inproc] 已把 PyInstaller 的隔离子进程替换为进程内调用")

    spec = ROOT / "packaging" / "bfda.spec"
    # 诊断用：允许把产物写到别处（`BFDA_DIST` / `BFDA_WORK`），
    # 这样排查"打包后才崩"的问题时不必覆盖正式 dist。
    dist = Path(os.environ.get("BFDA_DIST", str(ROOT / "dist")))
    work = Path(os.environ.get("BFDA_WORK", str(ROOT / "build")))
    args = ["pyinstaller", "--noconfirm", "--clean",
            "--distpath", str(dist), "--workpath", str(work), str(spec)]

    # 与命令行等价：直接调 PyInstaller 的 run
    os.chdir(ROOT)
    from PyInstaller.__main__ import run

    try:
        run(args[1:])
    except SystemExit as exc:                                     # PyInstaller 用 SystemExit
        return int(exc.code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
