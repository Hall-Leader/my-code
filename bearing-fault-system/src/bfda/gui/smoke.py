"""GUI 冒烟自检（离屏运行，无需显示器）。

为什么要有这个：界面代码最容易"写完没跑过就交付"，而 Qt 的崩溃往往在
构造窗口时才暴露。本脚本用 `QT_QPA_PLATFORM=offscreen` 真建窗口、真跑一次诊断，
把结果落到 reports/gui_smoke.png，并且**逐页触发一次刷新**，
确保六个页签都能构造、信号都能连上。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda.gui.smoke
"""

from __future__ import annotations

import os
import shutil
import sys
import time


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from pathlib import Path

    # ⚠️ 顺序纪律：ONNX Runtime 必须先于 PyQt5 载入，否则做推理的那一步会崩
    # （PyQt5 → onnxruntime 实测报 DLL load failed / access violation）。
    # 软件正式入口也是这样做的，见 bfda/app.py。
    import onnxruntime  # noqa: F401

    from PyQt5.QtWidgets import QApplication

    from ..config import REPORTS_DIR
    from ..data.windows import load_manifest
    from .main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    app.processEvents()
    print(f"✓ 主窗口构造成功，页签数 {win.tabs.count()}："
          + "，".join(win.tabs.tabText(i) for i in range(win.tabs.count())))

    # 1) 模型管理页刷新（会去读权重与报告）
    win.model_page.refresh()
    text = win.model_page.text.toPlainText()
    print(f"✓ 模型管理页渲染 {len(text)} 字符；含 CNN 权重条目：{'1D-CNN' in text}")
    assert "1D-CNN" in text, "模型管理页没读到 CNN 权重"

    # 2) 造一个临时"用户数据"场景：拿清单里的测试集记录当外部输入。
    #    目录名带上 "12k"，让采样率能从上级目录推断出来（与真实 CWRU 目录一致）。
    man = load_manifest()
    rec = next(r for r in man["records"] if r["split"] == "test" and r["state"] == "IR")
    smoke_dir = REPORTS_DIR / "_gui_smoke_input" / "12k Drive End Bearing Fault Data"
    fake = smoke_dir / f"{rec['state']}_smoke.mat"
    _copy_mat(Path(rec["path"]), fake)
    win.set_mat_files([fake])
    app.processEvents()
    print(f"✓ 数据页载入 1 个文件：{fake.name}（真值 {rec['state']} {rec['size_inch']} in）")

    # 3) 信号可视化：绘图 + 特征计算
    win.signal_page.combo.setCurrentIndex(0)
    win.signal_page.plot_current()
    win.signal_page.compute_features()
    assert "特征（窗口均值）" in win.signal_page.feat_text.toPlainText()
    print("✓ 信号页：波形绘制 + 特征计算 + 特征库 CSV 落盘 均成功")

    # 4) 诊断页：诊断在 QThread 中执行，必须等结果回来再断言，
    #    否则会偶发 verdict={}（不是诊断失败，是脚本读得太早）。
    win.diag_page.combo.setCurrentIndex(0)
    win.diag_page.diagnose_current()
    deadline = time.time() + 60.0
    while not win.last_results and time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert win.last_results, "诊断任务在 60 s 内没有返回结果"
    verdict = win.last_results[0].verdict
    print(f"✓ 诊断页：结论 {verdict.get('state')}，尺寸 {verdict.get('size')}，"
          f"载荷 {verdict.get('load_hp')}")
    assert verdict.get("state") == rec["state"], f"GUI 诊断结论与真值不符：{verdict}"

    # 5) 导出报告
    from .report import build_report

    out = REPORTS_DIR / "gui_smoke_report.docx"
    build_report(out, title="GUI 冒烟测试报告", author="自检",
                 results=win.last_results, rul=None,
                 include_model=True, include_boundary=True)
    print(f"✓ 报告导出：{out}（{out.stat().st_size / 1024:.1f} KB）")
    assert out.stat().st_size > 5000

    # 6) 截图存档（离屏渲染，用于人工确认布局没炸）
    shot = REPORTS_DIR / "gui_smoke.png"
    win.grab().save(str(shot))
    print(f"✓ 界面截图：{shot}（{shot.stat().st_size / 1024:.1f} KB）")

    shutil.rmtree(smoke_dir.parent, ignore_errors=True)
    (REPORTS_DIR / "_gui_smoke_input.mat").unlink(missing_ok=True)
    print("\nGUI 冒烟自检全部通过。")
    return 0


def _copy_mat(src: Path, dst: Path) -> None:
    """把清单里的原始 .mat 复制成一份"用户数据"，模拟外部导入。"""

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


if __name__ == "__main__":
    raise SystemExit(main())
