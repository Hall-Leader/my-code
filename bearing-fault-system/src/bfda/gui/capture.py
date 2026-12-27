"""真窗口截图：给交付文档提供界面证据（离屏渲染 ≠ 真实窗口）。

与 `gui.smoke` 的区别：本脚本**不设** `QT_QPA_PLATFORM=offscreen`，
用真实 Windows 窗口渲染后 `grab()` 存图，能反映字体、布局、控件实际观感。
每个页签各存一张，供使用说明与测试报告引用。

用法（需要有桌面会话）：
    set PYTHONPATH=src
    .venv\\Scripts\\python.exe -m bfda.gui.capture
产物：reports/figures/ui_<n>_<page>.png
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import onnxruntime  # noqa: F401  顺序纪律：ORT 必须先于 Qt，见 bfda/app.py

    from PyQt5.QtWidgets import QApplication

    from ..config import REPORTS_DIR
    from ..data.inventory import load_from_rpm
    from ..data.windows import load_manifest
    from .main_window import MainWindow

    outdir = REPORTS_DIR / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = outdir / "_capture_input"
    tmp.mkdir(exist_ok=True)

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1400, 900)
    win.show()
    app.processEvents()

    # 造输入：一条正常基线 + 一条内圈故障 + 一条滚动体小尺寸（覆盖三类结论）
    man = load_manifest()
    recs = man["records"]
    picks = [
        next(r for r in recs if r["split"] == "test" and r["state"] == "Normal"),
        next(r for r in recs if r["split"] == "test" and r["state"] == "IR"),
        next(r for r in recs if r["rel"] == "Ball/0007/B007_0.mat"),
    ]
    files: list[Path] = []
    for i, r in enumerate(picks):
        p = tmp / f"{r['kind'].replace('@', '')}_{i}.mat"
        p.write_bytes(Path(r["path"]).read_bytes())
        files.append(p)

    win.set_mat_files(files)
    app.processEvents()

    saved: list[str] = []

    def snap(idx: int, name: str, title: str = "") -> None:
        win.tabs.setCurrentIndex(idx)
        app.processEvents()
        p = outdir / f"ui_{name}.png"
        win.grab().save(str(p))
        saved.append(f"{p.name} ({p.stat().st_size // 1024} KB){title}")

    # 1 数据管理（补一行元数据）
    x, rpm, _k = win.diag.read_mat(files[0])
    win.data_page._add_row(files[0].name, int(x.size), rpm, load_from_rpm(rpm), "CWRU 驱动端")
    snap(0, "1_data")

    # 2 信号可视化：先单条绘图 + 特征，再切到对比视图
    win.signal_page.combo.setCurrentIndex(1)
    win.signal_page.plot_current()
    win.signal_page.compute_features()
    app.processEvents()
    snap(1, "2_signal")

    win.signal_page.combo.setCurrentIndex(0)      # 正常基线
    win.signal_page.combo_b.setCurrentIndex(1)    # 对比内圈故障
    win.signal_page.compare_with()
    app.processEvents()
    snap(1, "2b_compare", "  ← 对比视图")

    # 3 故障诊断（批量）
    win.tabs.setCurrentWidget(win.diag_page)
    win.diag_page.diagnose_all()
    app.processEvents()
    snap(2, "3_diagnosis")

    # 4 诊断历史（累积了刚才 3 条）
    win.history_page.refresh_all()
    app.processEvents()
    snap(3, "4_history")

    # 5 模型管理
    win.model_page.refresh()
    app.processEvents()
    snap(5, "5_model")

    # 6 报告导出
    snap(6, "6_report")

    # 7 寿命预测（未选择文件夹的状态）
    snap(4, "7_rul")

    shutil.rmtree(tmp, ignore_errors=True)
    print("已保存界面截图：")
    for s in saved:
        print("  ", s)
    print(f"目录：{outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
