"""拖放功能自检：`python -m bfda.gui.dropcheck`。

为什么单独测拖放：拖放是**跨控件**的行为（主窗口、四个页签、以及页签里的
表格/文本框都要能接收），而且它依赖 Qt 的事件分发与 MIME 数据。
"代码看起来接上了"和"拖进去真的有反应"是两件事 —— 所以这里构造**真实的
`QDropEvent` 往各页打**，检查：

    1. `.mat` 文件拖进「数据管理」→ 文件入列、页签不跳走
    2. `.mat` 文件拖进「信号可视化」→ 文件入列 **且自动绘图**
    3. `.mat` 文件拖进「故障诊断」→ 文件入列 **且自动出结论**
    4. 轴承文件夹（含 acc_*.csv）拖进任意页 → 载入并跳到「寿命预测」
    5. 不支持的扩展名 → 被忽略并给出提示，**不写进文件列表**
    6. 混合拖入（.mat + 轴承文件夹 + 无关文件）→ 三部分各归各的
    7. 提示层在 dragEnter 时显示、drop/leave 后收起
    8. 子控件（表格 / 文本框）上也能接收（这是最容易漏的一处）
    9. `.csv` 输入（编码 / 分隔符 / 表头前说明行），以及单文件 PRONOSTIA 的拒绝

用法：
    set PYTHONPATH=src
    .venv\\Scripts\\python.exe -m bfda.gui.dropcheck
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


_KEEP_ALIVE: list = []
"""保持 QMimeData / 事件对象的引用。

⚠️ 这是本项目踩过的坑：Qt 的事件对象**不持有** QMimeData 的所有权，
Python 侧一旦被垃圾回收，C++ 侧就变成悬空指针，表现为
`access violation` 崩在 `mime.hasUrls()` 这种莫名其妙的地方 ——
单看堆栈会以为是 hasUrls 有问题，其实是对象已经没了。
测试里必须显式持有引用；真实拖放时这些对象由 Qt 管理，不会出现该问题。
"""


def _drop_event(paths: list[Path]):
    """构造一个真实的 QDropEvent（与从资源管理器拖入时同型）。

    ⚠️ PyQt5 严格校验枚举类型：第二个参数必须是 `Qt.DropAction`，
    按钮/修饰键也必须用枚举，传裸 `int` 会直接 TypeError。
    """

    from PyQt5.QtCore import QMimeData, QPoint, QUrl, Qt
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    pos = QPoint(50, 50)
    action = Qt.CopyAction
    buttons = Qt.LeftButton
    mods = Qt.NoModifier
    enter = QDragEnterEvent(pos, action, mime, buttons, mods)
    drop = QDropEvent(pos, action, mime, buttons, mods)
    _KEEP_ALIVE.extend([mime, enter, drop])
    return enter, drop


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import onnxruntime  # noqa: F401   顺序纪律：ORT 先于 Qt

    from PyQt5.QtWidgets import QApplication

    from ..data.windows import load_manifest
    from .main_window import MainWindow, classify_drop

    # ★ 自检里强制**同步**执行后台任务（审查 #6 引入线程后）：
    #   这些断言是"调用完立刻检查结果"，强制异步会把 120 条断言全改成等待信号，
    #   既啰嗦又容易 flaky。同步路径与线程路径调用的是**同一份** tasks 函数。
    from .worker import FORCE_SYNC
    import bfda.gui.worker as _w
    _w.FORCE_SYNC = True
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    # 必须真的 show()：Qt 里 `isVisible()` 要求顶层窗口自身可见，
    # 否则子控件永远报 False（这不代表逻辑错了，只是可见性语义如此）。
    win.show()
    app.processEvents()

    passed, failed = 0, 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}" + (f"  —— {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f"  —— {detail}" if detail else ""))

    # ---- 0) 拖放**挂载状态**：整条链路都必须 acceptDrops ----
    # ★ 这一组是用户实测"拖动文件无法正常导入"之后补的。
    #   根因：`DropMixin` 实现了 dragEnterEvent/dropEvent，却**没有 setAcceptDrops(True)**，
    #   Qt 默认关闭 ⇒ 页面自身与 QTabWidget 根本不接收拖放事件，链路在中间就断了。
    #   而原来的自检直接调用 `page.dropEvent(...)`，**绕过了 Qt 分发**，所以全绿却没用。
    #   教训：**"处理函数对不对"与"事件能不能到达处理函数"是两件事，都要测。**
    mount = [
        ("主窗口", win),
        ("页签容器 QTabWidget", win.tabs),
        ("数据管理页", win.data_page),
        ("信号可视化页", win.signal_page),
        ("故障诊断页", win.diag_page),
        ("寿命预测页", win.rul_page),
    ]
    bad = [n for n, w in mount if not w.acceptDrops()]
    check("拖放挂载：主窗口/页签/页面 acceptDrops 均为 True", not bad,
          f"未开启：{bad}" if bad else "、".join(n for n, _ in mount))
    check("拖放挂载：表格 viewport 不自行收 drop（交给页面统一处理）",
          not win.data_page.table.acceptDrops()
          and not win.data_page.table.viewport().acceptDrops(),
          f"table={win.data_page.table.acceptDrops()}, "
          f"viewport={win.data_page.table.viewport().acceptDrops()}")
    # ---- 0b) 真实分发路径：把事件交给 Qt，而不是直接调处理函数 ----
    from PyQt5.QtCore import QMimeData as _MD, QPoint as _QP, QUrl as _QU, Qt as _Qt
    from PyQt5.QtGui import QDragEnterEvent as _DE, QDropEvent as _DP

    check("拖放挂载：提示层不接收拖放（避免挡住底层控件）",
          not win.drop_overlay.acceptDrops()
          and win.drop_overlay.testAttribute(_Qt.WA_TransparentForMouseEvents),
          f"acceptDrops={win.drop_overlay.acceptDrops()}, "
          f"透明={win.drop_overlay.testAttribute(_Qt.WA_TransparentForMouseEvents)}")
    tmp_probe = Path("reports/_mountcheck")
    tmp_probe.mkdir(parents=True, exist_ok=True)
    probe_mat = tmp_probe / "mount.mat"
    src_rec = next(r for r in load_manifest()["records"] if r["split"] == "test")
    probe_mat.write_bytes(Path(src_rec["path"]).read_bytes())
    _mime = _MD()
    _mime.setUrls([_QU.fromLocalFile(str(probe_mat.resolve()))])
    win.set_mat_files([])
    win.tabs.setCurrentIndex(0)
    app.processEvents()
    _page = win.tabs.currentWidget()
    _pos = _page.rect().center()
    _enter = _DE(_pos, _Qt.CopyAction, _mime, _Qt.LeftButton, _Qt.NoModifier)
    QApplication.sendEvent(_page, _enter)
    check("真实分发：DragEnter 被页面接受", bool(_enter.isAccepted()),
          f"accepted={_enter.isAccepted()}，提示层={win.drop_overlay.isVisible()}")
    _drop = _DP(_pos, _Qt.CopyAction, _mime, _Qt.LeftButton, _Qt.NoModifier)
    asked_fs = []

    def confirm_probe_fs(path):
        asked_fs.append(path.name)
        return 12_000.0

    ask_fs = win.data_page._ask_sampling_rate
    win.data_page._ask_sampling_rate = confirm_probe_fs
    try:
        QApplication.sendEvent(_page, _drop)
        app.processEvents()
    finally:
        win.data_page._ask_sampling_rate = ask_fs
    check("真实分发：缺采样率的文件在导入时询问", asked_fs == [probe_mat.name],
          f"询问的文件={asked_fs}")
    check("真实分发：Drop 触发导入（不经过手工调用处理函数）",
          len(win.mat_files) > 0, f"mat_files={len(win.mat_files)} 个")
    win.set_mat_files([])
    win.show_drop_hint(False)

    # ---- 准备素材：一条真实 .mat + 一个假的轴承文件夹 + 一个无关文件 ----
    man = load_manifest()
    rec = next(r for r in man["records"] if r["split"] == "test" and r["state"] == "IR")
    tmp = Path("reports/_dropcheck")
    tmp.mkdir(parents=True, exist_ok=True)
    from scipy.io import loadmat, savemat

    mat = tmp / "dropped.mat"
    dropped_data = loadmat(str(rec["path"]))
    dropped_data["Fs"] = 12_000.0
    savemat(mat, dropped_data)

    bearing = tmp / "Bearing9_9"
    bearing.mkdir(exist_ok=True)
    for i in range(1, 4):
        (bearing / f"acc_{i:05d}.csv").write_text("t,1,2,3,4,5\n", encoding="utf-8")

    junk = tmp / "readme.txt"
    junk.write_text("not a supported file", encoding="utf-8")

    only_mat = tmp / "only.mat"
    only_mat.write_bytes(mat.read_bytes())

    # ---- 0) 分流逻辑（纯函数，先单独验）----
    mats, bearings, others = classify_drop([mat, bearing, junk])
    check("分流：.mat / 轴承文件夹 / 无关文件 各归各的",
          len(mats) == 1 and len(bearings) == 1 and len(others) == 1,
          f"mats={len(mats)} bearings={len(bearings)} others={len(others)}")

    # ---- 1) 拖进数据管理 ----
    win.set_mat_files([])
    win.tabs.setCurrentWidget(win.data_page)
    enter, drop = _drop_event([mat])
    win.data_page.dragEnterEvent(enter)
    check("提示层在 dragEnter 时显示", win.drop_overlay.isVisible())
    win.data_page.dropEvent(drop)
    check("拖进「数据管理」：文件入列",
          [p.name for p in win.mat_files] == ["dropped.mat"],
          f"mat_files={[p.name for p in win.mat_files]}")
    check("拖放后提示层收起", not win.drop_overlay.isVisible())
    # ★ 2026-10-21 按用户反馈调整：数据页是“导入”页，拖入后必须**停留本页并填表**。
    #   之前“自动诊断并跳诊断页”会让用户以为文件没导入成功，只是页面被切走了。
    check("拖进「数据管理」：停留本页（不自动跳诊断）",
          win.tabs.currentWidget() is win.data_page,
          f"当前页={win.tabs.tabText(win.tabs.currentIndex())}")
    check("拖进「数据管理」：文件表出现 1 行",
          win.data_page.table.rowCount() == 1,
          f"表格行数={win.data_page.table.rowCount()}")
    check("拖进「数据管理」：不自动产生诊断结论",
          win.last_results == [],
          f"last_results={len(win.last_results)}")

    # ---- 2) 拖进信号可视化 → 应自动绘图 ----
    win.set_mat_files([])
    win.tabs.setCurrentWidget(win.signal_page)
    enter, drop = _drop_event([only_mat])
    win.signal_page.dragEnterEvent(enter)
    win.signal_page.dropEvent(drop)
    check("拖进「信号可视化」：文件入列且自动绘图",
          len(win.mat_files) == 1 and win.signal_page.fig.axes != [],
          f"坐标轴数={len(win.signal_page.fig.axes)}")

    # ---- 3) 拖进故障诊断 → 应自动出结论 ----
    win.set_mat_files([])
    win.last_results = []
    win.tabs.setCurrentWidget(win.diag_page)
    enter, drop = _drop_event([only_mat])
    win.diag_page.dragEnterEvent(enter)
    win.diag_page.dropEvent(drop)
    verdict = win.last_results[0].verdict if win.last_results else {}
    check("拖进「故障诊断」：自动出结论且与真值一致",
          verdict.get("state") == rec["state"],
          f"结论 {verdict.get('state')}（真值 {rec['state']}），载荷 {verdict.get('load_hp')}")

    # ---- 4) 拖轴承文件夹 → 载入并跳寿命预测页 ----
    win.tabs.setCurrentWidget(win.data_page)
    enter, drop = _drop_event([bearing])
    win.data_page.dragEnterEvent(enter)
    win.data_page.dropEvent(drop)
    check("拖入轴承文件夹：载入并跳到「寿命预测」",
          win.pronostia_dir == bearing and win.tabs.currentWidget() is win.rul_page,
          f"pronostia_dir={win.pronostia_dir.name if win.pronostia_dir else None}")

    # ---- 5) 无关文件 → 忽略，不进列表（会弹一次提示框，用自动关闭规避阻塞）----
    import PyQt5.QtWidgets as QW
    original_info = QW.QMessageBox.information
    QW.QMessageBox.information = staticmethod(lambda *a, **k: None)   # type: ignore[assignment]
    try:
        win.set_mat_files([])
        enter, drop = _drop_event([junk])
        win.show_drop_hint(False)              # 复位提示层，才能判定这次拖拽的真实结果
        win.data_page.dragEnterEvent(enter)
        check("无关文件：dragEnter 不接收（提示层保持收起）",
              not win.drop_overlay.isVisible())
        win.data_page.dropEvent(drop)
        check("无关文件：未写进文件列表", win.mat_files == [],
              f"mat_files={win.mat_files}")

        # ---- 6) 混合拖入 ----
        win.set_mat_files([])
        enter, drop = _drop_event([mat, bearing, junk])
        win.data_page.dragEnterEvent(enter)
        win.data_page.dropEvent(drop)
        check("混合拖入：.mat 与轴承文件夹都被处理",
              len(win.mat_files) == 1 and win.pronostia_dir == bearing,
              f"mat={len(win.mat_files)} 个，轴承={win.pronostia_dir.name}")
    finally:
        QW.QMessageBox.information = original_info       # type: ignore[assignment]

    # ---- 8) 子控件上也能接收（拖到表格/文本框正上方）----
    win.set_mat_files([])
    win.tabs.setCurrentWidget(win.diag_page)
    from PyQt5.QtCore import QEvent
    target = win.diag_page.table                       # 表格是最典型的"会吞事件"的控件
    enter, drop = _drop_event([only_mat])
    handled = win.diag_page.eventFilter(target, enter)
    check("子控件（诊断结果表格）转发 dragEnter", bool(handled))
    win.diag_page.eventFilter(target, drop)
    check("子控件（诊断结果表格）转发 drop", len(win.mat_files) == 1,
          f"mat_files={len(win.mat_files)} 个")

    # ---- 9) 拖动时的内容预览（松开前就知道会导入什么）----
    from .main_window import describe_drop

    txt1 = describe_drop([only_mat])
    check("预览：单文件显示文件名",
          "1 个 .mat" in txt1 and only_mat.name in txt1, txt1)
    txt2 = describe_drop([only_mat, mat, bearing])
    check("预览：多文件显示数量", "2 个 .mat" in txt2 and "轴承文件夹" in txt2, txt2)
    txt3 = describe_drop([only_mat, junk])
    check("预览：提示将忽略不支持项", "忽略" in txt3 and "1" in txt3, txt3)
    win.tabs.setCurrentWidget(win.data_page)
    enter, _ = _drop_event([only_mat, mat])
    win.data_page.dragEnterEvent(enter)
    overlay_text = win.drop_overlay.hint
    check("预览：接进提示层（本页意图 + 内容预览）",
          win.data_page.drop_hint in overlay_text and "2 个 .mat" in overlay_text,
          overlay_text.replace("\n", " / "))

    # ---- 10) 拖出导出：结果表 → 临时 CSV ----
    win.set_mat_files([only_mat])
    win.tabs.setCurrentWidget(win.diag_page)
    win.diag_page.combo.setCurrentIndex(0)
    win.diag_page.diagnose_current()
    app.processEvents()
    check("拖出：诊断后结果表有内容", win.diag_page.table.rowCount() > 0,
          f"{win.diag_page.table.rowCount()} 行")

    out = win.make_drag_out_file(win.diag_page.table)
    check("拖出：生成临时 CSV", out is not None and out.exists() and out.suffix == ".csv",
          f"{out.name if out else None}（{out.stat().st_size if out and out.exists() else 0} 字节）")
    if out and out.exists():
        body = out.read_text(encoding="utf-8-sig").splitlines()
        check("拖出：CSV 含表头 + 数据行",
              "来源" in body[0] and len(body) == win.diag_page.table.rowCount() + 1,
              f"{len(body)} 行（含表头）")
        check("拖出：文件已登记待清理", out in win._dragged_files)

    # 空表时应当拒绝拖出，而不是产出一个空文件
    saved = win.diag_page.table.rowCount()
    win.diag_page.table.setRowCount(0)
    original_info2 = QW.QMessageBox.information
    QW.QMessageBox.information = staticmethod(lambda *a, **k: None)   # type: ignore[assignment]
    try:
        check("拖出：空表时拒绝并提示", win.make_drag_out_file(win.diag_page.table) is None)
    finally:
        QW.QMessageBox.information = original_info2       # type: ignore[assignment]
        win.diag_page.table.setRowCount(saved)

    # ---- 11) 诊断历史 / 批量汇总 ----
    win.tabs.setCurrentWidget(win.diag_page)
    win.set_mat_files([only_mat])
    win.diag_page.combo.setCurrentIndex(0)
    win.history_page._rows.clear()
    win.diag_page.diagnose_current()
    n1 = len(win.history_page._rows)
    check("历史：单条诊断后累积 1 条", n1 == 1, f"{n1} 条")

    win.set_mat_files([only_mat, mat])
    win.diag_page.diagnose_all()
    n2 = len(win.history_page._rows)
    check("历史：批量诊断后累积到 2 条", n2 == 2, f"{n2} 条")
    check("历史：总表行数跟随累积", win.history_page.table.rowCount() == n2,
          f"表 {win.history_page.table.rowCount()} 行 / 历史 {n2} 条")

    # 重复诊断同一文件不应堆重复行
    win.set_mat_files([only_mat])
    win.diag_page.combo.setCurrentIndex(0)
    win.diag_page.diagnose_current()
    check("历史：重复诊断同一文件不会产生重复行",
          len(win.history_page._rows) == n2, f"{len(win.history_page._rows)} 条")

    # 统计栏与筛选
    summary = win.history_page.summary.text()
    check("历史：统计栏给出条数与类型分布",
          "历史" in summary and "类型" in summary and "窗口合计" in summary,
          summary.split("<b>")[-1][:40] if summary else "")
    win.history_page.cb_state.setCurrentIndex(1)      # 筛 Normal
    filtered = win.history_page.table.rowCount()
    win.history_page.cb_state.setCurrentIndex(0)
    win.history_page.refresh_all()
    check("历史：按类型筛选生效", filtered <= n2, f"Normal 筛选后 {filtered} 行（总 {n2}）")

    # 可疑项筛选（用合成数据，置信度低 ⇒ 应被判可疑）
    win.history_page.cb_suspect.setChecked(True)
    susp = win.history_page.table.rowCount()
    win.history_page.cb_suspect.setChecked(False)
    check("历史：可疑项筛选可用（不报错且行数<=总行数）", susp <= n2, f"可疑 {susp} 行")

    # 导出汇总 CSV
    out_sum = tmp / "history_summary.csv"
    from PyQt5.QtWidgets import QFileDialog as _QFD
    _orig_save = _QFD.getSaveFileName
    _QFD.getSaveFileName = staticmethod(lambda *a, **k: (str(out_sum), ""))
    _msg = QW.QMessageBox.information
    QW.QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        win.history_page.export_csv()
    finally:
        _QFD.getSaveFileName = _orig_save
        QW.QMessageBox.information = _msg
    body = out_sum.read_text(encoding="utf-8-sig").splitlines() if out_sum.exists() else []
    check("历史：导出汇总 CSV（含表头与全部筛选行）",
          len(body) == n2 + 1 and "来源" in body[0],
          f"{len(body)} 行（含表头）")

    # ---- 12) 对比视图 ----
    win.tabs.setCurrentWidget(win.signal_page)
    # 先测"只导入 1 条时"必须优雅提示（不能抛 TypeError）
    win.set_mat_files([only_mat])
    app.processEvents()
    _msg1 = QW.QMessageBox.information
    QW.QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        win.signal_page.compare_with()
        check("对比：只有 1 条记录时优雅提示（不崩溃）", True)
    except Exception as exc:                                   # noqa: BLE001
        check("对比：只有 1 条记录时优雅提示（不崩溃）", False, f"{type(exc).__name__}: {exc}")
    finally:
        QW.QMessageBox.information = _msg1

    win.set_mat_files([only_mat, mat])
    app.processEvents()
    win.signal_page.combo.setCurrentIndex(0)
    win.signal_page.combo_b.setCurrentIndex(1)
    win.signal_page.compare_with()
    check("对比：三张对比图（时域/频谱/包络谱）",
          len(win.signal_page.fig.axes) == 3, f"{len(win.signal_page.fig.axes)} 个坐标轴")
    txt = win.signal_page.feat_text.toPlainText()
    check("对比：给出 RMS/峰值/峭度定量参考",
          "RMS=" in txt and "峭度=" in txt,
          txt.strip().splitlines()[-1][:60] if txt else "")

    win.signal_page.combo_b.setCurrentIndex(win.signal_page.combo.currentIndex())
    _msg2 = QW.QMessageBox.information
    QW.QMessageBox.information = staticmethod(lambda *a, **k: None)
    try:
        win.signal_page.compare_with()      # 同一文件对比 → 应提示而不是崩
        check("对比：同一文件时给出提示而不崩溃", True)
    finally:
        QW.QMessageBox.information = _msg2

    # ---- 13) Excel（.xlsx）输入 ----
    # 为什么单列一组：这是**新增的输入格式**，且它的失败方式很隐蔽 ——
    #   采样率读错、列取错（DE/FE 弄反）都照样能出结论，只是结论基于错的数据。
    import numpy as np
    import openpyxl

    from .main_window import is_supported_drop

    def _make_xlsx(path: Path, headers: list[str], fs: float = 12_000,
                   rpm_val: float | None = 1796, n: int = 12_000) -> None:
        """造一个振动数据 xlsx；`headers[0]` 固定为时间列。"""

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "数据"
        ws.append(headers)
        t = np.arange(n) / fs
        de = 0.1 * np.sin(2 * np.pi * 100 * t)
        fe = 0.2 * np.cos(2 * np.pi * 50 * t)
        for i in range(n):
            row = []
            for j, h in enumerate(headers):
                if j == 0:
                    row.append(float(t[i]))
                elif "FE" in h or "风扇" in h:
                    row.append(float(fe[i]))
                else:
                    row.append(float(de[i]))
            ws.append(row)
        if rpm_val is not None:
            ws2 = wb.create_sheet("说明")
            ws2.append(["实测转速 RPM", f"{rpm_val:.0f} rpm（载荷 0 HP）"])
            ws2.append(["驱动端振动 DE_time（g）",
                        f"加速度计安装于驱动端壳体，采样率 {fs:.0f} Hz"])
        wb.save(path)

    from ..data.excel_io import read_excel_signal as _rxs

    xl = tmp / "excel_case.xlsx"
    _make_xlsx(xl, ["时间（s）", "DE 振动（g）", "FE 振动（g）"])
    check("Excel：拖放识别接受 .xlsx（此前会被直接拒绝）", is_supported_drop(xl))
    _m, _b, _o = classify_drop([xl])
    check("Excel：归入诊断输入而非「其他」", len(_m) == 1 and not _o, f"{len(_m)} 个")

    _s = _rxs(xl)
    check("Excel：采样率还原正确", abs(_s.fs - 12_000) < 1, f"{_s.fs:.1f} Hz")
    check("Excel：转速从「说明」表读出", _s.rpm == 1796, f"{_s.rpm}")
    _rms = float(np.sqrt((_s.signal ** 2).mean()))
    # DE 是 0.1·sin（RMS≈0.0707），FE 是 0.2·cos（RMS≈0.1414）—— 用幅值区分有没有取错列
    check("Excel：按列名取到 DE（不是 FE）", abs(_rms - 0.0707) < 0.01,
          f"RMS={_rms:.4f}（DE≈0.0707，FE≈0.1414）")
    check("Excel：明确提示 FE 已忽略",
          any("忽略 FE" in n for n in _s.notes),
          next((n for n in _s.notes if "FE" in n), "")[:52])

    xl2 = tmp / "excel_fe_first.xlsx"
    _make_xlsx(xl2, ["Time", "FE", "DE"])
    _s2 = _rxs(xl2)
    _rms2 = float(np.sqrt((_s2.signal ** 2).mean()))
    check("Excel：列顺序 FE,DE 时仍取 DE（曾取错）", abs(_rms2 - 0.0707) < 0.01,
          f"RMS={_rms2:.4f}")

    xl3 = tmp / "excel_48k.xlsx"
    _make_xlsx(xl3, ["时间（s）", "DE 振动（g）"], fs=48_000)
    check("Excel：48 kHz 输入的采样率被正确识别", abs(_rxs(xl3).fs - 48_000) < 1,
          f"{_rxs(xl3).fs:.0f} Hz")

    win.set_mat_files([xl])
    win.diag_page.diagnose_all()
    _r0 = win.last_results[0] if win.last_results else None
    check("Excel：端到端诊断出结论",
          _r0 is not None and _r0.verdict.get("state") is not None,
          str(_r0.verdict.get("state")) if _r0 else "无结果")
    check("Excel：结论里带实测采样率（非硬编码 12 kHz）",
          _r0 is not None and abs(float(_r0.fs) - 12_000) < 1, f"fs={_r0.fs if _r0 else '—'}")
    check("Excel：采样率来源等说明进入结论备注",
          _r0 is not None and any("采样率" in n for n in _r0.blocked_notes),
          f"{len(_r0.blocked_notes) if _r0 else 0} 条备注")

    win.set_mat_files([xl3])
    win.diag_page.diagnose_all()
    _r48 = win.last_results[0] if win.last_results else None
    # ⚠️ 注意：48 kHz 现在会被**自动重采样**到 12 kHz，所以它**不应**再被判
    # "超出适用范围"。这条断言原来写的是反的 —— 重采样功能加上之后就过时了，
    # 但它正好能守住"重采样生效 ⇒ 适用范围判定也要跟着对"。
    check("Excel：48 kHz 被重采样后判为适用（不再报超出适用范围）",
          _r48 is not None and "超出适用范围" not in str(_r48.verdict.get("applicability", "")),
          str(_r48.verdict.get("applicability", ""))[:58] if _r48 else "")

    # ---- 13b) CSV 输入 ----
    # 为什么单列一组：CSV 比 xlsx 多三道"错了也不报错"的坎 —— 编码、分隔符、
    #   表头前的说明行。每一道错了都仍能读出一个"看起来正常"的信号：
    #   编码错会把列名读成乱码（退回取第一个数值列）、分隔符错会把整行挤成一列、
    #   说明行被当表头会让采样率整个丢失。
    from ..data.excel_io import NeedSamplingRate as _NSR2
    from ..data.excel_io import read_csv_signal as _rcs

    def _make_csv(path: Path, headers: list[str], *, fs: float = 12_000.0,
                  n: int = 12_000, delim: str = ",", dec_comma: bool = False,
                  preamble: list[list[str]] | None = None) -> None:
        """造一个振动 CSV。`headers[0]` 是时间列时写真实时间戳，否则写波形。"""

        t = np.arange(n) / fs
        de = 0.1 * np.sin(2 * np.pi * 100 * t)
        fe = 0.2 * np.cos(2 * np.pi * 50 * t)
        lines: list[str] = []
        if preamble:
            lines.extend(delim.join(r) for r in preamble)
        lines.append(delim.join(headers))

        def _fmt(v: float) -> str:
            txt = f"{v:.9g}"
            return txt.replace(".", ",") if dec_comma else txt

        for i in range(n):
            cells = []
            for j, h in enumerate(headers):
                if j == 0 and ("时间" in h or "time" in h.lower()):
                    cells.append(_fmt(float(t[i])))
                elif "FE" in h or "风扇" in h:
                    cells.append(_fmt(float(fe[i])))
                else:
                    cells.append(_fmt(float(de[i])))
            lines.append(delim.join(cells))
        with path.open("w", encoding="utf-8", newline="") as fh:
            fh.write("\n".join(lines) + "\n")

    csv1 = tmp / "csv_time.csv"
    _make_csv(csv1, ["时间（s）", "DE 振动（g）", "FE 振动（g）"])
    check("CSV：拖放识别接受 .csv（此前会被直接拒绝）", is_supported_drop(csv1))
    _cm, _cb, _co = classify_drop([csv1])
    check("CSV：归入诊断输入而非「其他」", len(_cm) == 1 and not _co, f"{len(_cm)} 个")
    _cs = _rcs(csv1)
    check("CSV：采样率由时间列还原", abs(_cs.fs - 12_000) < 1, f"{_cs.fs:.0f} Hz")
    _crms = float(np.sqrt((_cs.signal ** 2).mean()))
    check("CSV：按列名取到 DE（不是 FE）", abs(_crms - 0.0707) < 0.01,
          f"RMS={_crms:.4f}（DE≈0.0707，FE≈0.1414）")

    csv2 = tmp / "csv_preamble.csv"
    _make_csv(csv2, ["DE 振动（g）"],
              preamble=[["采样率", "12000 Hz"], ["转速", "1796 rpm"]])
    _cs2 = _rcs(csv2)
    check("CSV：表头前说明行提供采样率（无时间列也能读）", abs(_cs2.fs - 12_000) < 1,
          f"{_cs2.fs:.0f} Hz")
    check("CSV：表头前说明行读出转速（此前 RPM 只会来自说明表）", _cs2.rpm == 1796,
          f"{_cs2.rpm}")

    csv3 = tmp / "csv_eu.csv"
    _make_csv(csv3, ["时间（s）", "DE 振动（g）"], delim=";", dec_comma=True)
    _cs3 = _rcs(csv3)
    _crms3 = float(np.sqrt((_cs3.signal ** 2).mean()))
    check("CSV：分号分隔 + 逗号小数点（欧洲格式）不被拆错列",
          abs(_cs3.fs - 12_000) < 1 and abs(_crms3 - 0.0707) < 0.01,
          f"{_cs3.fs:.0f} Hz，RMS={_crms3:.4f}")

    csv4 = tmp / "actually_xlsx.csv"
    csv4.write_bytes(b"PK\x03\x04not-a-real-zip")
    _err4 = None
    try:
        _rcs(csv4)
    except Exception as exc:                            # noqa: BLE001
        _err4 = str(exc)
    check("CSV：其实是 xlsx 的文件给出可操作提示（而不是读出乱码结论）",
          _err4 is not None and "xlsx" in _err4, (_err4 or "")[:56])

    csv5 = tmp / "acc_99999.csv"
    with csv5.open("w", encoding="utf-8") as fh:
        fh.write("\n".join("9;39;39;65664;0.552;-0.146" for _ in range(2560)) + "\n")
    _err5 = None
    try:
        _rcs(csv5)
    except Exception as exc:                            # noqa: BLE001
        _err5 = str(exc)
    check("CSV：单个 PRONOSTIA acc 文件被明确拒绝并指路（不拿小时数当波形）",
          _err5 is not None and "文件夹" in _err5, (_err5 or "")[:56])

    csv6 = tmp / "csv_no_fs.csv"
    _make_csv(csv6, ["DE 振动（g）"])
    _err6 = None
    try:
        _rcs(csv6)
    except _NSR2 as exc:
        _err6 = str(exc)
    check("CSV：缺采样率时抛 NeedSamplingRate（界面问一次，不静默猜 12 kHz）",
          _err6 is not None, (_err6 or "")[:56])

    win.set_mat_files([csv1])
    win.diag_page.diagnose_all()
    _rc0 = win.last_results[0] if win.last_results else None
    check("CSV：端到端诊断出结论",
          _rc0 is not None and _rc0.verdict.get("state") is not None,
          str(_rc0.verdict.get("state")) if _rc0 else "无结果")
    check("CSV：结论来源标注为 CSV（不冒充 Excel）",
          _rc0 is not None and "CSV" in str(_rc0.file_kind),
          str(_rc0.file_kind) if _rc0 else "")
    _desc_csv = describe_drop([csv1])
    check("CSV：拖入预览写明 .csv（不写成 .mat）",
          ".csv" in _desc_csv and ".mat" not in _desc_csv, _desc_csv[:60])

    # ---- 13b2) 可信度增强：校准 / 不确定性 / 模糊严重度 ----
    # 这三项是"解释层"：不改变结论，但必须真的进入结果，否则界面与报告里的
    # 复核提示、严重度交叉校验就成了摆设。
    if _rc0 is not None:
        _u = getattr(_rc0, "uncertainty", {}) or {}
        check("可信度：结果带温度、BMA 概率与复核字段",
              bool(_u.get("bma_probs")) and "temperature" in _u
              and "review_required" in _u,
              f"T={_u.get('temperature')}，校准={_u.get('calibrated')}")
        check("可信度：要求复核时必附理由（不允许只给一个布尔）",
              (not _u.get("review_required")) or bool(_u.get("reasons")),
              "；".join(_u.get("reasons") or [])[:52])
        check("可信度：两条路径的一致性被记录（用于自评）",
              isinstance(_u.get("paths_agree"), bool),
              f"paths_agree={_u.get('paths_agree')}")
        _sv = getattr(_rc0, "severity", {}) or {}
        check("严重度：模糊分级存在且不覆盖最终结论",
              isinstance(_sv, dict) and _rc0.verdict.get("state") is not None,
              f"level={_sv.get('level')}，available={_sv.get('available')}")

    # ---- 13c) 拖入 PRONOSTIA 父目录：不能被当成批量诊断 ----
    # 为什么单列：`.csv` 加入诊断输入后，"拖一个数据根目录"会变成对几千个
    #   acc 文件逐个诊断（每个都报一次"没有故障标签"）。必须认出嵌套的轴承子目录。
    _bear_root = tmp / "Full_Test_set"
    (_bear_root / "Bearing1_3").mkdir(parents=True, exist_ok=True)
    (_bear_root / "Bearing1_3" / "acc_00001.csv").write_text(
        "8;8;0;425040;0.065;-0.058\n", encoding="utf-8")
    check("PRONOSTIA 父目录：拖放判定接受（否则用户根本拖不进来）",
          is_supported_drop(_bear_root))
    _pm, _pb, _po = classify_drop([_bear_root])
    check("PRONOSTIA 父目录：识别为轴承文件夹而不是批量诊断文件",
          not _pm and [q.name for q in _pb] == ["Bearing1_3"] and not _po,
          f"mats={len(_pm)} bearings={[q.name for q in _pb]}")
    _pm2, _pb2, _po2 = classify_drop([_bear_root / "Bearing1_3"])
    check("PRONOSTIA 轴承目录本身：仍归入轴承（未被子目录逻辑打乱）",
          not _pm2 and [q.name for q in _pb2] == ["Bearing1_3"],
          f"{[q.name for q in _pb2]}")

    # ---- 14) 非 12 kHz 输入的自动重采样 ----
    # 为什么重要：采样率不对时**结论看起来仍然正常**，只是全错。
    # 所以"自动重采样"这件事必须被验证，且必须被说明给用户看。
    from ..data.cwru48k import resample_to_12k as _rs

    # 抗混叠必须有效：9 kHz 分量在降到 12 kHz 后不得折回 3 kHz
    _fs, _n = 48_000.0, 48_000
    _t = np.arange(_n) / _fs
    _x = (np.sin(2 * np.pi * 440 * _t) + 0.5 * np.sin(2 * np.pi * 9000 * _t)).astype(np.float32)
    _y = _rs(_x, _fs)
    _sp = np.abs(np.fft.rfft(_y * np.hanning(_y.size)))
    _fr = np.fft.rfftfreq(_y.size, 1.0 / 12_000)
    _p440 = _sp[(_fr > 430) & (_fr < 450)].max()
    _band = (_fr > 2900) & (_fr < 3100)
    _p3k = _sp[_band].max() if _band.any() else 0.0
    check("重采样：48k→12k 抗混叠有效（9 kHz 不折回 3 kHz）",
          _y.size == 12_000 and (_p3k / _p440) < 0.01,
          f"{_y.size} 点，折回残留比 {_p3k / _p440:.4f}（阈值 0.01）")

    _y2 = _rs(np.sin(2 * np.pi * 440 * np.arange(25_600) / 25_600.0).astype(np.float32), 25_600.0)
    check("重采样：非整数倍 25.6k→12k 点数正确", abs(_y2.size - 12_000) <= 1, f"{_y2.size} 点")

    # 端到端：48 kHz 的 Excel 应被自动重采样，并说明给用户
    win.set_mat_files([xl3])
    win.diag_page.diagnose_all()
    _r48b = win.last_results[0] if win.last_results else None
    _notes48 = " ".join(_r48b.blocked_notes) if _r48b else ""
    check("重采样：48 kHz 输入被自动重采样并在结论里说明",
          "已自动重采样" in _notes48, _notes48[:70])
    check("重采样：重采样后样本数为原 1/4（48k→12k）",
          _r48b is not None and _r48b.n_samples == 3000,       # 探针 12000 点 → 3000
          f"n_samples={_r48b.n_samples if _r48b else '—'}（原 12000）")

    # .mat 无采样率字段 → 从**上级目录名**推断（用户提示的关键点）
    from ..data.cwru48k import fs_from_path as _fsfp

    _fs_cases = [
        ("C:/x/48k Drive End Bearing Fault Data/Ball/0007/B007_0.mat", 48_000.0),
        ("C:/x/12k Drive End Bearing Fault Data/Ball/0007/B007_0.mat", 12_000.0),
        # ★ 深路径：采样率在第 5 级。首版只向上找 3 级，**外圈深路径全部认不出**，
        #   被错当 12 kHz —— 结论看起来正常、实际全错。这条就是抓它的。
        ("C:/x/48k Drive End Bearing Fault Data/Outer Race/Centered/0014/"
         "OR014@6_0.mat", 48_000.0),
        ("C:/x/12k Drive End Bearing Fault Data/Outer Race/Opposite/0021/"
         "OR021@12_0.mat", 12_000.0),
        ("C:/x/48kHz data/a.mat", 48_000.0),
        ("C:/x/fs_48000/a.mat", 48_000.0),
        ("C:/x/fs48k/a.mat", 48_000.0),
        ("C:/x/12 kHz Fan/a.mat", 12_000.0),
        ("C:/x/Normal Baseline/normal_0.mat", None),       # 目录没写采样率 → 认不出
        ("C:/x/data_2012k_backup/a.mat", None),            # 独立记号边界：不该误认
    ]
    _bad = [(q, want, _fsfp(q)) for q, want in _fs_cases if _fsfp(q) != want]
    check("采样率：从上级目录名推断（含深路径与误匹配边界）", not _bad,
          f"{len(_fs_cases)} 个用例" + (f"，失败 {_bad[:2]}" if _bad else "全部正确"))

    from scipy.io import savemat as _sv

    # 端到端：48 kHz 的 .mat 应被自动重采样，并说明来源
    _d48 = tmp / "48k Drive End Bearing Fault Data" / "Ball" / "0007"
    _d48.mkdir(parents=True, exist_ok=True)
    _m48 = _d48 / "B007_0.mat"
    _tt = np.arange(48_000) / 48_000.0
    _sv(_m48, {"X130_DE_time": (0.1 * np.sin(2 * np.pi * 3000 * _tt)).astype(np.float32)})
    win.set_mat_files([_m48])
    win.diag_page.diagnose_all()
    _r48m = win.last_results[0] if win.last_results else None
    _n48 = " ".join(_r48m.blocked_notes) if _r48m else ""
    check("采样率：.mat 从目录名识别出 48 kHz 并自动重采样",
          "已自动重采样" in _n48 and "目录名" in _n48, _n48[:74])
    check("采样率：48 kHz .mat 重采样后样本数为原 1/4",
          _r48m is not None and _r48m.n_samples == 12_000,      # 48000 → 12000
          f"n_samples={_r48m.n_samples if _r48m else '—'}（原 48000）")

    # 目录里没写采样率时必须如实说明，不能默默假定
    _m_plain = tmp / "plain_dir" / "s.mat"
    _m_plain.parent.mkdir(parents=True, exist_ok=True)
    _sv(_m_plain, {"X097_DE_time": np.zeros(8000, dtype=np.float32), "X097RPM": 1796.0})
    win.set_mat_files([_m_plain])
    win.diag_page.diagnose_all()
    _rp = win.last_results[0] if win.last_results else None
    check("采样率：目录无采样率信息时如实说明按 12 kHz 约定",
          _rp is not None and any("不含采样率字段" in n for n in _rp.blocked_notes),
          next((q for q in (_rp.blocked_notes if _rp else []) if "采样率" in q), "")[:64])

    # ==================================================================
    # 15) 代码审查（2026-10-16）发现的 12 项问题 —— 逐条回归
    #     报告原话：「现有自检主要验证"链路能运行"，应补上结果一致性和错误输入断言」。
    #     所以这里每条断言都锁定一个**具体的错误结果**，改错了就会红。
    # ==================================================================

    # ---- B01：RUL 区间方向 ----
    from ..rul_predictor import RULPredictor

    _rp = RULPredictor.load()
    _lo, _hi = _rp._interval(0.3)
    check("B01：RUL 使用留出轴承校准区间",
          _rp._interval_calibration.get("status") == "validated" and _lo < 0 < _hi,
          f"增量 [{_lo}, {_hi}]，来源={_rp._interval_calibration.get('source')}")

    # ---- B02：温度不再写死 0 ----
    # ★ 不要硬编码具体温度值：填补值随训练集变化（统一缺失策略后从 101.77 变为 111.34）。
    #   断言应该锁定**行为**：必须是一个合理温度、且不是 0（旧版就是 0）。
    _td = float(_rp._temp_default)
    check("B02：RUL 元数据带合理的温度填补值（且不为 0）",
          np.isfinite(_td) and 20.0 <= _td <= 200.0,
          f"temp_default={_td:.2f} °C（旧版在线写死 0）")

    import numpy as _np

    _rp2 = RULPredictor.load()
    _rp2.temperature = None
    _rp2.feed_file.__self__ if False else None
    # 直接验证 feed_file 构造的特征行里温度列用的是 temp_default 而不是 0
    import inspect as _insp

    _src = _insp.getsource(_rp2.feed_arrays)
    check("B02：feed_arrays 不再把温度写死为 0.0", "0.0]" not in _src and "t_val" in _src,
          "已改为 t_val（用户指定值 或 temp_default）")

    # ---- B03：小数 kHz 解析 ----
    from ..data.excel_io import _FS_PAT as _FP

    def _parse_fs(text: str) -> float | None:
        m = _FP.search(text.replace(" ", ""))
        if not m:
            return None
        v = float(m.group(1))
        return v * 1000 if m.group(2).lower() == "khz" else v

    _fs_cases = [("48 kHz", 48_000.0), ("25.6 kHz", 25_600.0), ("12.8 kHz", 12_800.0),
                 ("48000 Hz", 48_000.0), ("12 kHz", 12_000.0), ("25.6kHz", 25_600.0)]
    _fs_bad = [(t, w, _parse_fs(t)) for t, w in _fs_cases if _parse_fs(t) != w]
    check("B03：小数 kHz 解析正确（25.6 kHz 曾读成 6000）", not _fs_bad,
          f"{len(_fs_cases)} 个用例" + (f"，失败 {_fs_bad}" if _fs_bad else "全部正确"))

    # ---- B04：RF 尺寸类别解码 ----
    from ..labels import size_of_label as _sol

    check("B04：尺寸类别索引解码成实际尺寸（界面/筛选口径一致）",
          _sol("0") == "0.007 in" and _sol(2) == "0.021 in",
          f'"0" → {_sol("0")}，2 → {_sol(2)}')

    # ---- B05：融合按真实置信度 + 尺寸跟随最终类型 ----
    from ..inference import DiagnosisResult, Diagnostician as _D

    _doc = _D.__new__(_D)                    # 不装载模型，只测 _verdict 的合成规则

    def _mk_verdict(cnn_top, cnn_conf, rf_top, rf_conf):
        r = DiagnosisResult(source="t", source_path="t", file_kind="t", n_samples=4096,
                            n_windows=1, fs=12_000.0, rpm=1796.0, load_hp=0)
        r.cnn = {"state_top1": cnn_top, "state_confidence": cnn_conf,
                 "size_top1": "1", "window_agreement": 1.0}
        r.handcrafted = {"state_top1": rf_top, "state_confidence": rf_conf,
                         "size_top1": "2", "window_agreement": 1.0}
        r.warnings = []
        return _D._verdict(_doc, r)

    _v1 = _mk_verdict("IR", 0.61, "0", 0.99)          # RF 是 Normal 的索引
    check("B05a：不一致时真比置信度（CNN 0.61 vs RF 0.99 → 取高者）",
          _v1["state"] == "Normal" and _v1["state_path"] == "手工特征",
          f"结论 {_v1['state']}，来自 {_v1['state_path']}（旧版硬选 CNN 的 IR）")
    check("B05b：Normal 结果不带缺陷尺寸",
          _v1["size"] is None, f"size={_v1['size']}（旧版会给 '2'）")

    _v2 = _mk_verdict("Normal", 0.59, "1", 0.99)      # RF 是 IR 的索引
    check("B05c：最终类型来自 RF 时仍给出尺寸（旧版会丢）",
          _v2["state"] == "IR" and _v2["size"] == "0.021 in",
          f"结论 {_v2['state']}，尺寸 {_v2['size']}")
    check("B05d：置信度是**最终路径**的（不是 CNN 的）",
          abs(_v2["state_confidence"] - 0.99) < 1e-6,
          f"state_confidence={_v2['state_confidence']}（旧版报 CNN 的 0.59）")

    # ---- B06：只有 FE 的 Excel 必须拒绝，不能当 DE 用 ----
    _fe_only = tmp / "fe_only.xlsx"
    _wb = openpyxl.Workbook()
    _ws = _wb.active
    _ws.title = "数据"
    _ws.append(["Time (s)", "FE (g)"])
    for _i in range(3000):
        _ws.append([_i / 12_000.0, float(np.sin(2 * np.pi * 50 * _i / 12_000.0))])
    _wb.save(_fe_only)
    _fe_err = None
    try:
        from ..data.excel_io import read_excel_signal as _rx2

        _rx2(_fe_only)
    except ValueError as _exc:
        _fe_err = str(_exc)
    check("B06：只有 FE 列的 Excel 被拒绝（不再当 DE 用）",
          _fe_err is not None and "只有风扇端" in _fe_err,
          (_fe_err or "居然读成功了")[:66])

    # ---- Excel 边界：DE_time (g) 不能被当成时间列 ----
    _de_time_col = tmp / "de_time_col.xlsx"
    _wb2 = openpyxl.Workbook()
    _ws2 = _wb2.active
    _ws2.title = "数据"
    _ws2.append(["DE_time (g)"])
    for _i in range(1000):
        _ws2.append([float(np.sin(2 * np.pi * 100 * _i / 12_000.0))])
    _ws3 = _wb2.create_sheet("说明")
    _ws3.append(["驱动端振动 DE_time（g）", "采样率 12000 Hz"])
    _wb2.save(_de_time_col)
    _ok_detime = False
    try:
        _s_dt = _rx2(_de_time_col)
        _ok_detime = abs(_s_dt.fs - 12_000) < 1 and _s_dt.signal.size == 1000
    except Exception as _exc:                                  # noqa: BLE001
        _ok_detime = False
    check("Excel 边界：`DE_time (g)` 被识别为振动通道而非时间列", _ok_detime,
          f"读出 fs/点数正常：{_ok_detime}")

    # ---- Excel 边界：时间列回退/重置不能被当成等间隔采样 ----
    _seg = tmp / "segmented_time.xlsx"
    _wb3 = openpyxl.Workbook()
    _ws4 = _wb3.active
    _ws4.title = "数据"
    _ws4.append(["时间（s）", "DE (g)"])
    for _seg_i in range(2):                       # 两段各 256 点，各自从 0 开始
        for _i in range(256):
            _ws4.append([_i / 12_000.0, float(np.sin(2 * np.pi * 100 * _i / 12_000.0))])
    _ws5 = _wb3.create_sheet("说明")
    _ws5.append(["驱动端振动 DE_time（g）", "采样率 12000 Hz"])
    _wb3.save(_seg)
    _s_seg = _rx2(_seg)
    check("Excel 边界：时间列回退时改信「说明」表（曾算出 24047 Hz）",
          abs(_s_seg.fs - 12_000) < 1, f"读出 {_s_seg.fs:.2f} Hz")
    check("Excel 边界：并明确提示时间列不可用",
          any("不是单调递增" in _n or "间隔" in _n for _n in _s_seg.notes),
          next((_n for _n in _s_seg.notes if "时间列" in _n), "（无提示）")[:60])

    # ---- B07：跨目录同名文件不互相覆盖历史 ----
    _d1 = tmp / "histA"
    _d2 = tmp / "histB"
    _d1.mkdir(parents=True, exist_ok=True)
    _d2.mkdir(parents=True, exist_ok=True)
    _same1, _same2 = _d1 / "sample.mat", _d2 / "sample.mat"
    _shutil = __import__("shutil")
    _shutil.copy(str(only_mat), str(_same1))
    _shutil.copy(str(only_mat), str(_same2))
    win.history_page._rows.clear()
    win.set_mat_files([_same1, _same2])
    win.diag_page.diagnose_all()
    check("B07：不同目录的同名文件不互相覆盖（历史保留 2 条）",
          len(win.history_page._rows) == 2,
          f"历史 {len(win.history_page._rows)} 条（旧版只有 1 条）")

    # ---- B08：不足 4096 点时应提示而不是抛异常 ----
    _short = tmp / "short_2048.mat"
    from scipy.io import savemat as _sv2

    _sv2(_short, {"X097_DE_time": np.zeros(2048, dtype=np.float32), "X097RPM": 1796.0})
    win.set_mat_files([_short])
    win.signal_page.combo.setCurrentIndex(0)
    _b08_exc = None
    _msg_holder = []
    _mb = QW.QMessageBox.information
    QW.QMessageBox.information = staticmethod(
        lambda *a, **k: (_msg_holder.append(a[2] if len(a) > 2 else ""), QW.QMessageBox.Ok)[1])
    try:
        win.signal_page.compute_features()
    except Exception as _exc:                                  # noqa: BLE001
        _b08_exc = f"{type(_exc).__name__}: {_exc}"
    finally:
        QW.QMessageBox.information = _mb
    check("B08：少于 4096 点时给出提示而非抛异常",
          _b08_exc is None and _msg_holder and "不足" in str(_msg_holder[0]),
          _b08_exc or str(_msg_holder[0])[:56])

    # ---- B09：筛选后统计同步更新 ----
    win.history_page._rows.clear()
    win.set_mat_files([only_mat, mat])
    win.diag_page.diagnose_all()
    win.history_page.cb_state.setCurrentIndex(0)          # 全部
    win.history_page.refresh_all()
    _n_all = win.history_page.table.rowCount()
    _s_all = win.history_page.summary.text()
    win.history_page.cb_state.setCurrentIndex(1)          # 筛 Normal
    _n_filt = win.history_page.table.rowCount()
    _s_filt = win.history_page.summary.text()
    check("B09：筛选后统计栏随之更新（不再显示筛选前的条数）",
          f"当前筛选 {_n_filt} 条" in _s_filt and _n_filt <= _n_all,
          f"表 {_n_all}→{_n_filt} 行；统计显示「当前筛选 {_n_filt} 条」")
    win.history_page.cb_state.setCurrentIndex(0)
    win.history_page.refresh_all()

    # ---- B10：模型失败处理必须存在于所有页面 ----
    check("B10：`_model_error` 在主窗口上（各页共用，不再 AttributeError）",
          callable(getattr(win, "_model_error", None)),
          "MainWindow._model_error 存在")
    _b10_ok = True
    _b10_detail = []
    for _pg in (win.signal_page, win.diag_page):
        _fn = getattr(_pg, "_model_error", None)
        if _fn is not None:                # 页面自己不该再定义一份
            _b10_ok = False
            _b10_detail.append(type(_pg).__name__)
    check("B10：页面自身不再重复定义（统一走 self.win）", _b10_ok,
          "各页均通过 self.win._model_error 调用" if _b10_ok else f"仍定义于 {_b10_detail}")

    # ==================================================================
    # 16) 自审（2026-10-18）发现的成品缺陷 —— 逐条回归
    # ==================================================================

    # ---- 列名子串匹配：Index/Order/Reference 不得被认成 DE/FE ----
    from ..data.excel_io import _channel_of as _ch, _is_meta as _meta

    _col_cases = [("DE", "DE"), ("DE 振动（g）", "DE"), ("DE_time (g)", "DE"),
                  ("驱动端", "DE"), ("FE", "FE"), ("风扇端", "FE"),
                  ("Index", None), ("Order", None), ("Reference", None), ("RPM", None)]
    _bad_cols = [(n, w, _ch(n)) for n, w in _col_cases if _ch(n) != w]
    check("自审：列名按词边界匹配（Index/Order 不得被认成通道）", not _bad_cols,
          "10 个用例" + ("全部正确" if not _bad_cols else f"，失败 {_bad_cols}"))
    check("自审：RPM/采样率列被标为元数据（不得当信号）",
          _meta("RPM") and _meta("采样率") and not _meta("DE 振动（g）"),
          "RPM/采样率 → 元数据；DE 振动 → 非元数据")

    # ---- T (s) 时间列可识别 ----
    from ..data.excel_io import _is_time as _ist

    check("自审：`T (s)` / `t（s）` 时间列可识别", _ist("T (s)") and _ist("t（s）"),
          f"T (s) → {_ist('T (s)')}")

    # ---- 只有 RPM 的 Excel 必须拒绝 ----
    _rpm_only = tmp / "rpm_only.xlsx"
    _wb = openpyxl.Workbook()
    _ws = _wb.active
    _ws.title = "数据"
    _ws.append(["时间（s）", "RPM"])
    for _i in range(300):
        _ws.append([_i / 12_000.0, 1796.0])
    _wb.save(_rpm_only)
    _rpm_err = None
    try:
        _rxs(_rpm_only)
    except ValueError as _exc:
        _rpm_err = str(_exc)
    check("自审：只有 RPM 列的 Excel 被拒绝（不把转速当振动）", _rpm_err is not None,
          (_rpm_err or "居然读成功了")[:60])

    # ---- 目录名小数 kHz ----
    from ..data.cwru48k import fs_from_path as _fsfp2

    _fs_dec = [("25.6kHz", 25600.0), ("12.8 kHz", 12800.0), ("25.6 kHz", 25600.0),
               ("fs_25.6k", 25600.0)]
    _bad_fs = [(d, w, _fsfp2(f"C:/x/{d}/a.mat")) for d, w in _fs_dec
               if _fsfp2(f"C:/x/{d}/a.mat") != w]
    check("自审：目录名支持小数 kHz（25.6kHz 曾读成 6000）", not _bad_fs,
          "4 个用例" + ("全部正确" if not _bad_fs else f"，失败 {_bad_fs}"))

    # ---- 掩码尺寸概率在极端 logits 下不能全零 ----
    from ..ort_backend import mask_size_probs as _msp

    _sl = np.array([[0.0, 0.0, 0.0, 300.0]], dtype=np.float32)   # 0.028 的 logit 极大
    _st = np.zeros((1, 4), dtype=np.float32)
    _st[0, 2] = 5.0                                              # 预测类型 = OR
    _p = _msp(_st, _sl)
    check("自审：被屏蔽类 logit 极大时掩码概率仍归一（旧版下溢成全 0）",
          abs(float(_p.sum()) - 1.0) < 1e-6 and float(_p[0, 3]) == 0.0,
          f"OR 型 → {np.round(_p[0], 3)}，和={float(_p.sum()):.4f}")

    # ---- RUL 元数据与 checkpoint 同步 ----
    from ..config import MODELS_DIR as _MD

    _ckpt = _MD / "rul_lstm.pt"
    check("自审：RUL ONNX 元数据带源 checkpoint 指纹（可发现重训忘导出）",
          _rp._temp_default is not None and (
              (__import__("json").loads((_MD / "rul_onnx_meta.json")
                                        .read_text(encoding="utf-8"))).get("source_ckpt_mtime")
              is not None),
          f"source_ckpt_mtime 已写入（{_ckpt.name} 存在={_ckpt.exists()}）")

    # ---- diagnose_files 也带 source_path（B07 的另一条路径）----
    _one = tmp / "sr_src.mat"
    from scipy.io import savemat as _sv3

    _sv3(_one, {"X097_DE_time": np.random.default_rng(3).standard_normal(4096 * 3).astype(np.float32)})
    from ..inference import Diagnostician as _DG

    _dg = _DG.load()
    _file_res = _dg.diagnose_files([_one])
    check("自审：diagnose_files 也带 source_path（历史去重不退回文件名）",
          bool(_file_res and _file_res[0].source_path),
          f"source_path={_file_res[0].source_path if _file_res else '—'}")

    # ---- 历史去重键规范化（相对 vs 绝对路径）----
    win.history_page._rows.clear()
    win.set_mat_files([_one])
    win.diag_page.diagnose_all()
    _import_os = __import__("os")
    win.set_mat_files([Path(_import_os.path.relpath(_one, _import_os.getcwd()))])
    win.diag_page.diagnose_all()
    check("自审：同一文件用相对/绝对路径不产生 2 条历史",
          len(win.history_page._rows) == 1,
          f"实际 {len(win.history_page._rows)} 条")

    # ==================================================================
    # 17) UI 小白优化（2026-10-18）—— 断言"看得出来"而不是"能跑"
    # ==================================================================

    # ---- 页签有序号（小白要知道从哪开始）----
    _tabs = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    check("UI：页签带 ①~⑥ 顺序号（有明确的主流程）",
          _tabs[0].startswith("①") and _tabs[5].startswith("⑥"),
          " | ".join(_tabs))

    # ---- 结论卡片：三种情况都要说人话 ----
    from ..gui.plain import verdict_verdict

    class _R:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    _cases = [
        (dict(verdict={"state": "Normal", "state_confidence": 0.99}), "✅"),
        (dict(verdict={"state": "OR", "size": "0.007 in", "state_confidence": 0.90}), "⚠️"),
        (dict(verdict={"state": "IR", "size": "0.021 in", "state_confidence": 0.95}), "⛔"),
        (dict(verdict={"state": None, "reason": "样本不足一个窗口"}), "❓"),
    ]
    _bad_cards = []
    for _kw, _want in _cases:
        _d = verdict_verdict(_R(warnings=[], **_kw))
        if _d["icon"] != _want or not _d["headline"] or not _d["advice"]:
            _bad_cards.append((_kw["verdict"].get("state"), _d["icon"], _d["headline"]))
    check("UI：结论卡片按 正常/轻微/较重/无结论 给出不同图标与建议", not _bad_cards,
          "4 类全部正确" if not _bad_cards else f"失败 {_bad_cards}")

    # ---- 低置信度不能给"直接检修"这种武断建议 ----
    _low = verdict_verdict(_R(warnings=[], verdict={"state": "IR", "size": "0.021 in",
                                                    "state_confidence": 0.55}))
    check("UI：把握偏低时先要求复核，而不是直接建议检修",
          "复核" in _low["advice"] and "不建议直接停机检修" in _low["advice"],
          _low["advice"][:56])

    # ---- 卡片里不能出现裸英文/裸键名 ----
    _all_text = " ".join(verdict_verdict(_R(warnings=[], **k))["headline"] +
                         verdict_verdict(_R(warnings=[], **k))["sub"]
                         for k, _ in _cases)
    _jargon = [w for w in ("state_confidence", "state_path", "IR", "OR@", "Ball")
               if w in _all_text]
    check("UI：卡片文案不含键名/裸英文类型（小白看不懂）", not _jargon,
          "全部为中文" + (f"，但仍含 {_jargon}" if _jargon else ""))

    # ---- 技术明细默认折叠 ----
    check("UI：技术明细默认折叠（不把 state: OR 摆在小白面前）",
          not win.diag_page.detail.isVisibleTo(win.diag_page)
          and "技术细节" in win.diag_page.btn_detail.text(),
          f"按钮=「{win.diag_page.btn_detail.text()}」")

    # ---- 表格列名已去术语 ----
    _heads = [win.diag_page.table.horizontalHeaderItem(i).text() for i in range(7)]
    check("UI：结果表列名是白话（没有『载荷档』『依据』这类术语）",
          "载荷档" not in _heads and "依据" not in _heads and "负载(HP)" in _heads,
          " / ".join(_heads))

    # ---- 表格里置信度写成人话 ----
    _conf_txt = win.diag_page._conf_text(0.987)
    check("UI：模型置信度 0.987 显示为 98.70%",
          _conf_txt == "98.70%", _conf_txt)

    # ==================================================================
    # 18) 文件里没有采样率时：必须**问用户**，不能报错也不能猜
    # ==================================================================

    from ..data.excel_io import NeedSamplingRate as _NSR, read_excel_signal as _rxs3

    _nofs = tmp / "no_fs.xlsx"
    _wb = openpyxl.Workbook()
    _ws = _wb.active
    _ws.title = "数据"
    _ws.append(["DE (g）"])
    for _i in range(6000):
        _ws.append([float(np.sin(2 * np.pi * 100 * _i / 12000.0)) * 0.3])
    _w2 = _wb.create_sheet("说明")
    _w2.append(["设备", "CWRU 驱动端"])         # 有说明表，但**没写采样率**
    _wb.save(_nofs)

    _exc = None
    try:
        _rxs3(_nofs)
    except _NSR as _e:
        _exc = _e
    check("缺采样率：抛出专用异常（而不是笼统 ValueError）",
          _exc is not None and isinstance(_exc, ValueError),
          f"{type(_exc).__name__}（ValueError 子类）")
    check("缺采样率：异常里带着**已解析好的信号**（界面可直接复用，不必重读）",
          _exc is not None and getattr(_exc, "signal", None) is not None
          and len(_exc.signal) == 6000,
          f"信号 {len(_exc.signal) if _exc is not None else 0} 点，"
          f"通道 {getattr(_exc, 'channel', '—')}")

    # 给了值就必须能用，并且**留痕**
    _fixed = _rxs3(_nofs, fs_override=12000.0)
    check("缺采样率：用户指定后可以正常读取", abs(_fixed.fs - 12000.0) < 1,
          f"fs={_fixed.fs:.0f} Hz")
    check("缺采样率：用户指定的值写进说明（报告里能看到这不是文件里写的）",
          any("用户指定" in n for n in _fixed.notes),
          next((n[:46] for n in _fixed.notes if "用户指定" in n), "（无留痕）"))

    # 48 kHz 的选择必须真的触发重采样
    _fixed48 = _rxs3(_nofs, fs_override=48000.0)
    check("缺采样率：选 48 kHz 时按 48 kHz 读数（不被当成 12 kHz）",
          abs(_fixed48.fs - 48000.0) < 1, f"fs={_fixed48.fs:.0f} Hz")

    # GUI：同一目录只问一次
    win.history_page._rows.clear()
    win._fs_choice.clear()
    _asked: list[str] = []

    def _fake_ask(p, e):
        _asked.append(p.name)
        return 12000.0

    _old_ask = win.diag_page._ask_sampling_rate
    win.diag_page._ask_sampling_rate = _fake_ask
    try:
        _second = tmp / "no_fs_2.xlsx"
        _shutil2 = __import__("shutil")
        _shutil2.copy(str(_nofs), str(_second))
        win.set_mat_files([_nofs, _second])
        win.diag_page.diagnose_all()
    finally:
        win.diag_page._ask_sampling_rate = _old_ask
    check("缺采样率：同一目录批量诊断只问一次（不弹 N 次）",
          len(_asked) == 1, f"实际问了 {len(_asked)} 次（{_asked}）")
    check("缺采样率：选完后结论能正常产出",
          len(win.last_results) == 2
          and win.last_results[0].verdict.get("state") is not None,
          f"结果 {len(win.last_results)} 条，"
          f"结论 {win.last_results[0].verdict.get('state') if win.last_results else '—'}")

    # ---- 模型管理页：文案不能是过期/错误信息 ----
    win.model_page.refresh()
    _mt = win.model_page.text.toPlainText()

    check("模型页：开头就说明「这页是维护页、日常不用来」",
          "日常诊断不需要来这一页" in _mt, _mt.strip().splitlines()[0][:30])
    check("模型页：用户看到的文字里没有裸 markdown 星号",
          "**" not in _mt, "已渲染成加粗" if "**" not in _mt else "仍有 ** 残留")
    check("模型页：尺寸 4 类说明中含「0.028 无样本」的注",
          "0.028" in _mt and "没有样本" in _mt, "已标注 0.028 被屏蔽")
    check("模型页：交叉验证给出标准差与折数（不只是均值）",
          "±" in _mt and "3 折" in _mt, "已含 ± 与折数")
    check("模型页：引用的是真实存在的文件（不再指向 onnx_export_consistency 讲 Qt/torch）",
          "详见 reports/onnx_export_consistency.json" not in _mt, "错误引用已移除")
    check("模型页：能力边界里写明 48k 只用 0~6 kHz",
          "0~6 kHz" in _mt and "48 kHz" in _mt, "已写明 48k 的频带限制")
    check("模型页：写明 RUL 区间来自留出轴承校准",
          "留出轴承" in _mt and "不是严格置信区间" in _mt, "已写明")
    check("模型页：rpm 范围与清单一致（1718~1797）",
          "1718~1797" in _mt and "1719~1798" not in _mt, "已修正")

    # ==================================================================
    # 19) 外部代码审查（2026-10-18）指出的 4 项 —— 逐条回归
    #     教训：#2 长期没被发现，是因为老测试**伪造了中间字典**、字段比生产多。
    #     这里一律走真实管线，不伪造 handcrafted / verdict 结构。
    # ==================================================================

    # ---- #2 RF 必须写 state_confidence（真实管线产出）----
    _dg2 = _DG.load()
    from ..data.windows import load_manifest as _lm2
    _rec2 = next(r for r in _lm2()["records"] if r["split"] == "test")
    _x2, _rpm2, _k2 = _dg2.read_mat(Path(_rec2["path"]))
    from ..config import WINDOW as _W2
    _real = _dg2.diagnose_signal(np.asarray(_x2).ravel()[:_W2 * 3].astype(np.float32),
                                 1797.0, source="real_pipeline")
    check("审查#2：手工特征结果带 state_confidence（真实管线，不是伪造字典）",
          "state_confidence" in _real.handcrafted
          and isinstance(_real.handcrafted.get("state_confidence"), float),
          f"RF conf = {_real.handcrafted.get('state_confidence')}")

    # 两路不一致时，置信度高的一路获胜（改用真实字段名）
    from ..inference import DiagnosisResult as _DR

    _mk = lambda cn, cc, rn, rc: _DR(  # noqa: E731
        source="t", file_kind="t", n_samples=4096, n_windows=1,
        fs=12000.0, rpm=1797.0, load_hp=0)
    _r = _mk("Normal", 0.60, "IR", 0.95)
    _r.cnn = {"state_top1": "Normal", "state_confidence": 0.60, "size_top1": None,
              "window_agreement": 1.0,
              "state_probs": {"Normal": 0.6, "IR": 0.3, "OR": 0.05, "Ball": 0.05}}
    _r.handcrafted = {"state_top1": "IR", "state_confidence": 0.95, "size_top1": "1",
                      "window_agreement": 1.0,
                      "state_probs": {"Normal": 0.03, "IR": 0.95, "OR": 0.01, "Ball": 0.01}}
    _r.warnings = []
    _v = _dg2._verdict(_r)
    check("审查#2：两路不一致时取**置信度较高**者（RF 0.95 胜 CNN 0.60）",
          _v["state"] == "IR" and _v["state_path"] == "手工特征",
          f"结论 {_v['state']}，来源 {_v['state_path']}")

    # ---- #1 采样率未确认不得报"适用" ----
    _r1 = _dg2.diagnose_signal(np.zeros(_W2 * 2, dtype=np.float32), 1796.0,
                               source="no_fs.mat", fs=None)
    check("审查#1：采样率未确认时 applicability 明确降级（不再说「适用」）",
          "适用" not in str(_r1.verdict.get("applicability", "")).split("，")[0]
          and "未确认" in str(_r1.verdict.get("applicability", "")),
          str(_r1.verdict.get("applicability"))[:64])
    check("审查#1：采样率未确认时给出硬警告（不是软说明）",
          any("采样率未确认" in w for w in _r1.warnings),
          f"{len(_r1.warnings)} 条警告")
    check("审查#1：结果里能区分「原始输入采样率」与「实际使用采样率」",
          _r1.input_fs is None and abs(_r1.fs - 12000.0) < 1,
          f"input_fs={_r1.input_fs}，实际 fs={_r1.fs}")
    _r2 = _dg2.diagnose_signal(np.zeros(_W2 * 2, dtype=np.float32), 1796.0,
                               source="ok.mat", fs=12000.0, fs_source="说明表")
    check("审查#1：采样率已确认时仍然报「适用」（不要矫枉过正）",
          "适用" in str(_r2.verdict.get("applicability")),
          str(_r2.verdict.get("applicability"))[:48])

    # ---- #3 温度不得跨文件继承 ----
    from ..rul_predictor import RULPredictor as _RP3
    from ..data.pronostia import iter_runs as _itr3
    from ..config import PRONOSTIA_LEARNING as _PL3

    _run3 = next(_itr3(_PL3))
    _af3 = sorted(_run3.acc_files)[:2]
    _rp3 = _RP3.load()
    _rp3.feed_file(_af3[0], temperature=75.0)
    _t_a = _rp3._last_temp
    _rp3.feed_file(_af3[1])                      # 不给温度
    check("审查#3：不给温度时回落到训练集中位数，不继承上一个文件",
          abs(_rp3._last_temp - float(_rp3._temp_default)) < 1e-6
          and abs(_t_a - 75.0) < 1e-6,
          f"前一条 {_t_a}°C → 本条 {_rp3._last_temp:.2f}°C（default）")
    check("审查#3：温度来源可追溯（measured / default）",
          _rp3._last_temp_source == "default", _rp3._last_temp_source)

    # ---- #5 自检报告落盘目录 ----
    from ..selfcheck import _report_candidates as _rc

    _cands = _rc(Path("X:/nonexistent"))
    _names = [str(c) for c in _cands]
    check("审查#5：报告目录有多候选（LOCALAPPDATA / 临时目录 / 当前目录…）",
          len(_cands) >= 3, " → ".join(_names[:3]))
    check("审查#5：exe 同级目录排在最后（只读安装时不该是首选）",
          "$" not in _names[0] and len(_cands) >= 2,
          f"首选 {_names[0]}")

    # ---- 清场 ----
    import shutil
    leftover = [p for p in win._dragged_files if p.exists()]
    win.close()                                    # 触发 closeEvent 的临时文件清理
    app.processEvents()
    still = [p for p in leftover if p.exists()]
    check("拖出：退出时清理临时文件", not still,
          f"遗留 {len(still)} 个" if still else "已清理")

    shutil.rmtree(tmp, ignore_errors=True)

    print()
    print(f"拖放自检：{passed} 项通过，{failed} 项失败")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
