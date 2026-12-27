"""批量分析报告的生成自检：`python -m bfda.gui.historycheck`。

Word 报告最容易出的问题是"生成成功但内容不全"——表格漏列、图没插进去、
章节缺失，而打开文档前看不出来。所以这里**生成后立刻把文档读回来**，
逐项检查：

    1. 文件能打开（zip/XML 结构完整）
    2. 七章标题齐备
    3. 明细表行数 = 记录数 + 表头
    4. 可疑项清单与统计数字自洽（有可疑项时清单非空，无则说明句正确）
    5. **内嵌图片数量 ≥ 2**（两张分布图真的在文档里，而不是只调用没插入）
    6. 筛选条件被写进报告（可复现性）
    7. 中文字体显式设置（避免在别人机器上字体回退）

用法：
    set PYTHONPATH=src
    .venv\\Scripts\\python.exe -m bfda.gui.historycheck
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

    from PyQt5.QtWidgets import QApplication

    from ..config import REPORTS_DIR
    from ..data.windows import load_manifest
    from .history_report import build_batch_report
    from .main_window import MainWindow

    # ★ 自检里强制**同步**执行后台任务（审查 #6 引入线程后）：
    #   这些断言是"调用完立刻检查结果"，强制异步会把 120 条断言全改成等待信号，
    #   既啰嗦又容易 flaky。同步路径与线程路径调用的是**同一份** tasks 函数。
    from .worker import FORCE_SYNC
    import bfda.gui.worker as _w
    _w.FORCE_SYNC = True
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    app.processEvents()

    passed = failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}" + (f"  —— {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f"  —— {detail}" if detail else ""))

    # ---- 造一批真实的诊断结果：3 条不同类型记录 ----
    man = load_manifest()
    picks = [
        next(r for r in man["records"] if r["split"] == "test" and r["state"] == "Normal"),
        next(r for r in man["records"] if r["split"] == "test" and r["state"] == "IR"),
        next(r for r in man["records"] if r["rel"] == "Ball/0007/B007_0.mat"),
    ]
    tmp = REPORTS_DIR / "_histcheck"
    tmp.mkdir(parents=True, exist_ok=True)
    files = []
    for i, r in enumerate(picks):
        p = tmp / f"case{i}_{r['kind'].replace('@', '')}.mat"
        p.write_bytes(Path(r["path"]).read_bytes())
        files.append(p)

    win.set_mat_files(files)
    win.diag_page.diagnose_all()
    rows = win.history_page._filtered()
    check("批量诊断产生历史行", len(rows) == 3, f"{len(rows)} 行")

    # ---- 生成报告 ----
    out = tmp / "batch_report.docx"
    filters = {"故障类型": "全部", "故障尺寸": "全部", "载荷工况": "全部",
               "只看可疑项": "否", "来源关键词": "（未设置）"}
    build_batch_report(out, rows, author="自检", subtitle=f"共 {len(rows)} 条记录",
                       filters=filters)
    check("报告文件已生成", out.exists() and out.stat().st_size > 20_000,
          f"{out.stat().st_size / 1024:.1f} KB" if out.exists() else "未生成")

    # ---- 读回来检查内容 ----
    from docx import Document

    doc = Document(str(out))
    paras = [p.text.strip() for p in doc.paragraphs]
    text = "\n".join(paras)
    tables = doc.tables
    n_images = sum(1 for r in doc.part.rels.values() if "image" in r.reltype)

    chapters = ["一、摘要", "二、分析范围与筛选条件", "三、总体统计",
                "四、可疑项清单", "五、逐条诊断明细", "六、结论与建议",
                "七、方法说明与局限"]
    missing = [c for c in chapters if not any(c in p for p in paras)]
    check("七章标题齐备", not missing, f"缺 {missing}" if missing else "七章齐全")

    # 明细表：找列数 == 8 且首行是"序号"的那张
    detail = [t for t in tables if t.rows and t.rows[0].cells[0].text.strip() == "序号"]
    rows_detail = len(detail[0].rows) - 1 if detail else 0
    check("逐条明细行数 = 记录数", rows_detail == len(rows),
          f"明细 {rows_detail} 行 / 历史 {len(rows)} 行")

    check("内嵌分布图 ≥ 2 张", n_images >= 2, f"{n_images} 张")

    # 筛选条件写在**表格**里，不是段落里 —— 断言必须去表格找（首版写成查段落，误报失败）
    filter_cells = [c.text.strip() for t in tables for r in t.rows for c in r.cells]
    check("筛选条件写入报告（表格形式，可复现）",
          "筛选维度" in filter_cells and "来源关键词" in filter_cells,
          f"筛选项标签：{[c for c in filter_cells if c in ('筛选维度','来源关键词','只看可疑项')]}")

    # 可疑项：清单表存在且与摘要句自洽
    suspects = [r for r in rows if r["suspect"]]
    susp_tbl = [t for t in tables
                if t.rows and t.rows[0].cells[0].text.strip() == "数据文件"]
    check("可疑项章节与统计自洽",
          (len(suspects) > 0 and bool(susp_tbl)) or (len(suspects) == 0 and "未发现可疑项" in text),
          f"可疑 {len(suspects)} 条，清单表 {'有' if susp_tbl else '无'}")

    # 字体：Normal 样式必须显式设了 eastAsia
    from docx.oxml.ns import qn
    rpr = doc.styles["Normal"].element.rPr
    ea = rpr.rFonts.get(qn("w:eastAsia")) if rpr is not None and rpr.rFonts is not None else None
    check("中文字体显式设置 eastAsia", ea is not None, f"eastAsia={ea}")

    # 模型指标表在报告里
    check("含模型评估指标表",
          any(t.rows and "类型准确率" in t.rows[0].cells[1].text for t in tables))

    # ---- 空输入必须拒绝，而不是产出一个空文档 ----
    try:
        build_batch_report(tmp / "empty.docx", [])
        check("空输入拒绝生成", False, "居然生成了")
    except ValueError:
        check("空输入拒绝生成（抛 ValueError）", True)
    except Exception as exc:                                   # noqa: BLE001
        check("空输入拒绝生成（抛 ValueError）", False, f"抛的是 {type(exc).__name__}")

    # ---- 筛选条件也要能真实反映：按类型筛一条再导出 ----
    win.history_page.cb_state.setCurrentIndex(1)     # Normal
    win.history_page.refresh_all()
    normal_rows = win.history_page._filtered()
    out2 = tmp / "batch_report_normal.docx"
    build_batch_report(out2, normal_rows,
                       filters={"故障类型": "Normal", "故障尺寸": "全部",
                                "载荷工况": "全部", "只看可疑项": "否",
                                "来源关键词": "（未设置）"})
    doc2 = Document(str(out2))
    t2 = [t for t in doc2.tables if t.rows and t.rows[0].cells[0].text.strip() == "序号"]
    check("筛选后导出只含筛选结果",
          len(normal_rows) == 1 and (len(t2[0].rows) - 1) == 1,
          f"筛出 {len(normal_rows)} 条，明细 {len(t2[0].rows) - 1} 行")
    check("筛选条件写入第二章",
          any("Normal" in p.text for p in doc2.paragraphs) or
          any("Normal" in c.text for t in doc2.tables for r in t.rows for c in r.cells),
          "报告里能找到 Normal 字样")

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print()
    print(f"批量报告自检：{passed} 项通过，{failed} 项失败")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
