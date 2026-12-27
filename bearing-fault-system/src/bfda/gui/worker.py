# -*- coding: utf-8 -*-
"""后台任务线程（审查 #6：批量诊断 / RUL 不再阻塞界面）。

对外只有两样东西：
  * `TaskThread` —— 把任意 `fn(progress, should_stop, ask)` 放到子线程跑；
  * `run_task(...)` —— 统一入口；测试环境（无事件循环）下自动**同步**执行。

为什么要有同步回退：`dropcheck` 等自检直接调用界面方法并立刻断言结果，
如果强制异步，所有断言都要改成等待信号 —— 既啰嗦又更容易 flaky。
`FORCE_SYNC = True` 时走同步路径，行为与线程版一致（同一份 tasks 函数）。
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

from PyQt5.QtCore import QThread, pyqtSignal

# 自检/单元测试把它置 True：run_task 直接在当前线程执行
FORCE_SYNC = False


class TaskThread(QThread):
    """跑一个任务函数，把进度/结果/错误通过信号送回主线程。"""

    progress = pyqtSignal(int, int, str)          # done, total, message
    need_input = pyqtSignal(str, str)             # path_name, message
    done = pyqtSignal(object)                     # payload
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, fn: Callable[..., Any], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self._stop = False
        self._waiting = False
        self._answer: Any = None
        self._event = threading.Event()

    # ---- 供任务线程调用 ----
    def _emit_progress(self, done: int, total: int, message: str = "") -> None:
        self.progress.emit(int(done), int(total), str(message))

    def _should_stop(self) -> bool:
        return self._stop

    def _ask(self, path_name: str, message: str):
        """请求主线程询问用户；阻塞直到拿到答案或被取消。"""

        self._answer = None
        self._event.clear()
        self._waiting = True
        self.need_input.emit(str(path_name), str(message))
        while not self._event.wait(0.05):
            if self._stop:
                self._waiting = False
                return None
        self._waiting = False
        return self._answer

    # ---- 供主线程调用 ----
    def answer(self, value: Any) -> None:
        self._answer = value
        self._event.set()

    def request_stop(self) -> None:
        self._stop = True
        self._event.set()          # 若正在等输入，立刻解除

    # ---- 线程体 ----
    def run(self) -> None:                                  # noqa: D102
        try:
            payload = self._fn(self._emit_progress, self._should_stop, self._ask)
        except Exception as exc:                            # noqa: BLE001
            tb = traceback.format_exc(limit=4)
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{tb}")
            return
        if self._stop:
            self.cancelled.emit()
            return
        self.done.emit(payload)


def run_task(owner, fn, *,
             on_progress=None, on_done=None, on_failed=None,
             on_need_input=None, on_cancelled=None) -> TaskThread | None:
    """启动后台任务。

    `owner` 只需要有 `_task` 属性（用于防止并发启动）。
    返回 `TaskThread`；同步回退时返回 None（结果已经通过 `on_done` 交付）。
    """

    if FORCE_SYNC:
        def _progress(done, total, message=""):
            if on_progress:
                on_progress(done, total, message)

        def _ask(path_name, message):
            return on_need_input(path_name, message) if on_need_input else None

        try:
            payload = fn(_progress, lambda: False, _ask)
        except Exception as exc:                            # noqa: BLE001
            if on_failed:
                on_failed(f"{type(exc).__name__}: {exc}")
            return None
        if on_done:
            on_done(payload)
        return None

    th = TaskThread(fn, owner)
    if on_progress:
        th.progress.connect(on_progress)
    if on_done:
        th.done.connect(on_done)
    if on_failed:
        th.failed.connect(on_failed)
    if on_cancelled:
        th.cancelled.connect(on_cancelled)
    if on_need_input:
        th.need_input.connect(
            lambda path_name, message: th.answer(on_need_input(path_name, message)))
    th.start()
    return th
