"""拖放事件的**真实路径**探针（用 Qt 自己的 QTest 模拟，而不是手工构造事件）。

为什么需要它：`bfda.gui.dropcheck` 用**手工构造的 `QDragEnterEvent`/`QDropEvent`**
直接调用页面的处理函数，验证的是"我的处理逻辑对不对"；
但它**绕过了 Qt 的事件分发**（`QApplication` → 目标控件 → 事件过滤器）。
真实拖放走的是分发路径，两者可能出现差异 —— 用户反馈"拖进去没反应"，
而自检全绿，正是这类差异的典型表现。

本脚本通过 `QTest` + `QtGui.QDrag` 在**真实控件上**模拟一次拖放，
并把沿途的事件（Enter / Move / Drop / Leave）与各控件的 `acceptDrops()` 状态打出来，
用来回答三个问题：

    1. 事件到底有没有到达主窗口 / 当前页？
    2. 哪个控件把事件吞掉了？
    3. `mimeData().hasUrls()` 在分发路径里是否正常？

用法（开发机 / 打包产物都适用）：
    set PYTHONPATH=src
    .venv\\Scripts\\python.exe -m bfda.gui.dropprobe
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import onnxruntime  # noqa: F401  顺序纪律：ORT 先于 Qt

    from PyQt5.QtCore import QMimeData, QPoint, Qt, QUrl
    from PyQt5.QtGui import QDrag
    from PyQt5.QtWidgets import QApplication, QTabWidget

    from ..data.windows import load_manifest
    from .main_window import MainWindow, local_paths

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1200, 800)
    win.show()
    app.processEvents()

    # ---- 造一个真实的 .mat 输入 ----
    man = load_manifest()
    rec = next(r for r in man["records"] if r["split"] == "test")
    tmp = Path("reports/_dropprobe")
    tmp.mkdir(parents=True, exist_ok=True)
    mat = tmp / "probe.mat"
    mat.write_bytes(Path(rec["path"]).read_bytes())
    print(f"输入文件：{mat.resolve()}（{mat.stat().st_size} 字节）")

    # ---- 1) 控件挂载状态自检 ----
    print("\n[1] 控件 acceptDrops 状态")
    targets = [
        ("主窗口", win),
        ("页签容器 QTabWidget", win.tabs),
        ("当前页(数据管理)", win.tabs.currentWidget()),
        ("数据页表格", win.data_page.table),
        ("诊断页表格", win.diag_page.table),
        ("信号页画布", win.signal_page.canvas),
    ]
    for name, w in targets:
        print(f"    {name:22s} acceptDrops={w.acceptDrops()}  "
              f"visible={w.isVisible() if hasattr(w, 'isVisible') else '—'}")

    # ---- 2) 用 QTest 在真实控件上模拟拖放 ----
    print("\n[2] 真实分发路径模拟（QTest.mouseMove + QDrag）")
    from PyQt5.QtTest import QTest

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(mat))])
    print(f"    mimeData.hasUrls()={mime.hasUrls()}  "
          f"urls={[u.toLocalFile() for u in mime.urls()]}")
    print(f"    local_paths(mime)={[str(p) for p in local_paths(mime)]}")

    # 记录沿途事件
    from PyQt5.QtCore import QEvent, QObject

    seen: list[str] = []

    class Recorder(QObject):
        """只记录、不改变行为的事件过滤器（返回 False = 不拦截）。"""

        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag

        def eventFilter(self, obj, ev):                # noqa: N802, ANN001
            name = {QEvent.DragEnter: "DragEnter", QEvent.DragMove: "DragMove",
                    QEvent.DragLeave: "DragLeave", QEvent.Drop: "Drop"}.get(ev.type())
            if name:
                md = getattr(ev, "mimeData", lambda: None)()
                has = md.hasUrls() if md is not None else None
                seen.append(f"{self.tag}:{name}(urls={has})")
            return False

    _keep: list[QObject] = []

    def install(w, tag: str) -> None:                      # noqa: ANN001
        r = Recorder(tag)
        w.installEventFilter(r)
        _keep.append(r)        # 保住引用，别被 GC 掉（否则过滤器静默失效）

    install(win, "主窗口")
    install(win.tabs, "TabWidget")
    for tag, page in (("数据页", win.data_page), ("信号页", win.signal_page),
                      ("诊断页", win.diag_page)):
        install(page, tag)
    install(win.data_page.table, "数据表格")

    # 用 QDrag 起拖：exec_ 会进入 Qt 自己的拖放循环
    win.tabs.setCurrentIndex(0)
    app.processEvents()
    pos = win.tabs.currentWidget().rect().center()
    drag = QDrag(win.tabs.currentWidget())
    drag.setMimeData(mime)

    # offscreen 平台下 exec_ 不会真的阻塞，但要防止极端情况卡死
    from PyQt5.QtCore import QTimer
    QTimer.singleShot(1500, app.quit)
    result = drag.exec_(Qt.CopyAction)

    print(f"    QDrag.exec_ 返回: {result}")
    print("    沿途收到的事件：")
    for s in seen:
        print(f"      {s}")
    if not seen:
        print("      （无）—— 说明 offscreen 平台不派发真实拖放循环，见下方说明")

    # ---- 3) 用 QApplication.sendEvent 走一次真正的分发（不绕开 Qt）----
    print("\n[3] 用 sendEvent 走真实分发（问 Qt：这个事件该给谁）")
    from PyQt5.QtCore import QPoint as _QP
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent

    before = list(win.mat_files)
    target_widget = win.tabs.currentWidget()
    center = target_widget.rect().center()
    global_pos = target_widget.mapToGlobal(center)

    enter = QDragEnterEvent(center, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(target_widget, enter)
    app.processEvents()
    print(f"    发给「数据页」DragEnter：accepted={enter.isAccepted()}  "
          f"提示层可见={win.drop_overlay.isVisible()}")

    drop = QDropEvent(center, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(target_widget, drop)
    app.processEvents()
    print(f"    发给「数据页」Drop：accepted={drop.isAccepted()}  "
          f"mat_files {len(before)} -> {len(win.mat_files)}")

    # ---- 4) 最严格的一次：把事件交给 QApplication 自己找接收者 ----
    print("\n[4] 交给 QApplication 分发（Qt 自己决定目标控件）")
    before2 = list(win.mat_files)
    enter2 = QDragEnterEvent(center, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(win, enter2)
    print(f"    发给主窗口 DragEnter：accepted={enter2.isAccepted()}")
    drop2 = QDropEvent(center, Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(win, drop2)
    app.processEvents()
    print(f"    发给主窗口 Drop：accepted={drop2.isAccepted()}  "
          f"mat_files {len(before2)} -> {len(win.mat_files)}")

    print("\n" + "=" * 66)
    ok = len(win.mat_files) > 0
    print("结论：", "拖放链路可用（真实分发路径下文件成功入列）" if ok
          else "!! 拖放链路有问题：事件被接受但文件没入列，或事件未被接受")
    print("=" * 66)

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
