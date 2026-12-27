"""Word 报告导出（决策 D20）。

报告结构对齐报告文档表 10 的交付物要求，并刻意包含**能力边界**一节 ——
诊断软件的结论如果脱离适用范围，比没有结论更危险。

用 python-docx 生成；中文字体显式设置 `w:eastAsia`（只设 `font.name` 在中文 Word 里
可能回退到宋体/默认字体，这是 python-docx 的已知坑）。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..config import MODELS_DIR, REPORTS_DIR

SECTIONS = ("1. 系统与数据", "2. 诊断结果", "3. 寿命预测结果", "4. 模型与评估指标", "5. 能力边界与适用范围")


def _model_evidence() -> dict:
    """读取大修复算的紧凑证据；缺失时返回空字典，报告回退到旧口径。"""

    p = REPORTS_DIR / "model_evidence.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _set_font(doc, name: str = "宋体", size_pt: int = 10) -> None:
    """给整篇文档设置默认中文字体（含 eastAsia，否则中文可能不按预期显示）。"""

    from docx.oxml.ns import qn
    from docx.shared import Pt

    style = doc.styles["Normal"]
    style.font.name = name
    style.font.size = Pt(size_pt)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), name)


def _heading(doc, text: str, level: int = 1) -> None:
    from docx.oxml.ns import qn

    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")


def _table(doc, headers: list[str], rows: list[list[str]]) -> None:
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = "—" if v is None else str(v)


def build_report(
    path: Path,
    *,
    title: str,
    author: str = "",
    results: list | None = None,
    rul=None,
    include_model: bool = True,
    include_boundary: bool = True,
) -> Path:
    """生成 .docx 报告。返回实际写入的路径。"""

    from docx import Document
    from docx.shared import Pt

    doc = Document()
    _set_font(doc)

    doc.add_heading(title, level=0)
    meta = [f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"]
    if author:
        meta.append(f"作者/单位：{author}")
    meta.append("生成工具：轴承故障诊断与寿命预测系统")
    for m in meta:
        doc.add_paragraph(m, style="Normal")

    # ---------------- 1. 系统与数据
    _heading(doc, SECTIONS[0])
    if results:
        doc.add_paragraph(
            f"本次共分析 {len(results)} 份数据文件。诊断输入的适用条件为 "
            "CWRU 12 kHz 驱动端 DE 通道、载荷 0~3 HP；软件在导入时会做输入合理性检查，"
            "超出适用范围的情况在结果表的「提示」列中标注。")
        rows = [[r.source, getattr(r, "file_kind", ""), r.n_samples, r.n_windows, r.fs,
                 ("—" if r.rpm is None else f"{r.rpm:.0f}")] for r in results]
        _table(doc, ["数据文件", "类型", "采样点数", "可切窗数", "采样率 (Hz)", "转速 (rpm)"], rows)
    else:
        doc.add_paragraph("未包含数据概览。")

    # ---------------- 2. 诊断结果
    _heading(doc, SECTIONS[1])
    if results:
        from ..labels import STATE_NAMES

        zh = {"Normal": "正常", "IR": "内圈故障", "OR": "外圈故障", "Ball": "滚动体故障"}
        lines = ["诊断结论由两条独立路径给出并在软件内并列展示：",
                 "① 端到端 1D-CNN 双头模型（故障类型 + 故障尺寸）；",
                 "② 手工特征随机森林（时域 11 维 + 频域 7 维）。",
                 "实测表明严重度（故障尺寸）判定应以路径 ② 为准（见「模型与评估指标」）。"]
        for line in lines:
            doc.add_paragraph(line)
        rows = []
        for r in results:
            v = r.verdict
            rows.append([
                r.source,
                zh.get(str(v.get("state")), str(v.get("state"))),
                # 最终选中路径的置信度（与上一列结论对应），不是 CNN 的
                ("—" if v.get("state_confidence") is None
                 else f"{v['state_confidence']:.3f}"),
                v.get("size") or "—",
                ("—" if v.get("load_hp") is None else f"{v['load_hp']} HP"),
                v.get("state_source", ""),
                "；".join(r.warnings) if r.warnings else "在适用范围内",
            ])
        _table(doc, ["数据文件", "故障类型", "置信度", "故障尺寸", "载荷工况", "结论依据", "提示"], rows)

        # 逐条明细：概率分布写明，避免只给一个结论
        doc.add_paragraph("逐条概率明细（前 20 条）：", style="Normal")
        for r in results[:20]:
            parts = [f"● {r.source}"]
            if r.cnn:
                parts.append("   CNN 类型概率：" + "，".join(
                    f"{k} {v:.3f}" for k, v in r.cnn["state_probs"].items()))
                if r.cnn.get("size_probs"):
                    parts.append("   CNN 尺寸概率：" + "，".join(
                        f"{k} {v:.3f}" for k, v in r.cnn["size_probs"].items()))
            if r.handcrafted:
                parts.append("   手工特征类型概率：" + "，".join(
                    f"{k} {v:.3f}" for k, v in r.handcrafted["state_probs"].items()))
                if r.handcrafted.get("size_probs"):
                    parts.append("   手工特征尺寸概率：" + "，".join(
                        f"{k} {v:.3f}" for k, v in r.handcrafted["size_probs"].items()))
            for note in (r.blocked_notes or []):
                parts.append(f"   说明：{note}")
            u = getattr(r, "uncertainty", None) or {}
            if u:
                parts.append(
                    f"   可信度：合成熵 {u.get('entropy', '—')}，"
                    f"两路{'一致' if u.get('paths_agree') else '不一致'}"
                    + ("；建议复核" if u.get("review_required") else "")
                    + ("（置信度已做温度校准）" if u.get("calibrated") else ""))
            s = getattr(r, "severity", None) or {}
            if s.get("available"):
                parts.append(
                    f"   严重度交叉校验：模糊规则判为 {s.get('level')}，"
                    f"与尺寸档{s.get('agreement') or '无法比较'}")
            doc.add_paragraph("\n".join(parts), style="Normal")
    else:
        doc.add_paragraph("未包含诊断结果。")

    # ---------------- 3. 寿命预测
    _heading(doc, SECTIONS[2])
    if rul is not None and getattr(rul, "ok", False):
        doc.add_paragraph(f"预警等级：{rul.warning_level}（基线 MAD-z = {rul.warning_z}）")
        if rul.rul_hours is not None:
            doc.add_paragraph(
                f"剩余寿命点预测：{rul.rul_hours:.2f} h"
                f"；{rul.interval_text}")
            doc.add_paragraph(
                f"该预测是否可作为行动依据：{'是' if rul.informative else '否（处于退化平台期）'}")
        doc.add_paragraph(f"寿命尺度来源：{rul.scale_source}")
        doc.add_paragraph("说明：")
        for n in rul.notes:
            doc.add_paragraph(f"· {n}", style="List Bullet")
    else:
        doc.add_paragraph("未包含寿命预测结果。"
                          "（如需纳入，请在软件「寿命预测」页选择一个轴承文件夹并完成计算。）")

    # ---------------- 4. 模型与评估指标
    _heading(doc, SECTIONS[3])
    if include_model:
        rows = []
        ev = _model_evidence()
        rep = REPORTS_DIR / "diagnosis_multitask.json"
        if rep.exists():
            r = json.loads(rep.read_text(encoding="utf-8"))
            t, cv = r["test"], r.get("cv_train_pool", {})
            rows.append(["1D-CNN 双头（端到端）",
                         f"{t['state']['accuracy']:.4f} / 宏F1 {t['state']['macro_f1']:.4f}",
                         f"{t['size']['accuracy']:.4f}",
                         f"类型 {cv.get('state_accuracy_mean')}，尺寸 {cv.get('size_accuracy_mean')}"])
        hm = MODELS_DIR / "handcrafted_features.json"
        if hm.exists():
            m = json.loads(hm.read_text(encoding="utf-8"))
            rf_cv = ev.get("rf_cv") or {}
            rf_cv_txt = ("见《方法对照》一节" if not rf_cv else
                         f"类型 {rf_cv['state_mean']:.4f}±{rf_cv['state_std']:.4f} / "
                         f"尺寸 {rf_cv['size_mean']:.4f}±{rf_cv['size_std']:.4f}（三折分组）")
            rows.append(["随机森林（18 维手工特征）",
                         f"{m['test']['state_acc']:.4f} / 宏F1 {m['test']['state_macro_f1']:.4f}",
                         f"{m['test']['size_acc']:.4f}", rf_cv_txt])
        ec = REPORTS_DIR / "ensemble_comparison.json"
        if ec.exists():
            e = json.loads(ec.read_text(encoding="utf-8"))["rotation_summary"]
            rows.append(["概率平均集成（换载荷轮转）",
                         f"{e['ensemble']['state_acc_weighted']:.4f}",
                         f"{e['ensemble']['size_acc_weighted']:.4f}", "未优于 RF，差异不显著"])
        _table(doc, ["模型", "测试集（类型 准确率/宏F1）", "测试集（尺寸 准确率）", "交叉验证"], rows)
        if ec.exists():
            doc.add_paragraph(
                f"集成说明：换载荷轮转中集成类型 {e['ensemble']['state_acc_weighted']:.4f}、"
                f"尺寸 {e['ensemble']['size_acc_weighted']:.4f}；随机森林单路为 "
                f"{e['rf']['state_acc_weighted']:.4f} / {e['rf']['size_acc_weighted']:.4f}。"
                "集成未优于随机森林，尺寸甚至更低；差异只有个别窗口，不能据此宣称融合更优。")
        doc.add_paragraph(
            "评估口径说明：测试集为 14 条记录（每个「故障类型 × 故障尺寸」单元各 1 条，"
            "载荷 0/1/2/3 条数为 4/4/3/3）；交叉验证为确定性轮转，"
            "每折在每个单元上留 1 条记录，且留出记录与训练池的载荷不同（换载荷泛化）。")

        rr = REPORTS_DIR / "rul_report.json"
        if rr.exists():
            r = json.loads(rr.read_text(encoding="utf-8"))
            ev_rul = (ev.get("rul") or {})
            full = ev_rul.get("full") or {}
            lstm = full.get("lstm") or r["models"]["全量（各模型自己的有效行）"]["LSTM"]
            doc.add_paragraph("剩余寿命预测（训练 6 轴承 / 评估 11 轴承，训练集寿命先验口径）：")
            rows = [[s["segment"], s["n"], f"{s['mae_h']} h", f"{s['rmse_h']} h",
                     f"{s['bias_h']:+.3f} h"] for s in lstm["segments"] if s.get("n")]
            rows.append(["整体", lstm["n"], f"{lstm['mae_h']} h", f"{lstm['rmse_h']} h",
                         f"{lstm['bias_h']:+.3f} h"])
            _table(doc, ["寿命段", "样本数", "MAE", "RMSE", "偏差"], rows)
            med = full.get("median") or {}
            svr = full.get("svr") or {}
            if svr and med:
                doc.add_paragraph(
                    f"全量对比：LSTM {lstm['mae_h']} h，SVR {svr['mae_h']} h，"
                    f"中位数基线 {med['mae_h']} h（MAE）。")
            late = [s for s in lstm["segments"] if s.get("n")]
            late_med = [s for s in (med.get("segments") or []) if s.get("n")]
            if late and late_med:
                doc.add_paragraph(
                    f"末期（{late[-1]['segment']}）：LSTM MAE {late[-1]['mae_h']} h，"
                    f"中位数寿命基线 {late_med[-1]['mae_h']} h；末期应以预警等级与退化趋势为主。")
            cov = ev_rul.get("coverage") or []
            if cov:
                doc.add_paragraph(
                    "区间：80% 目标覆盖率下实际为 "
                    + "；".join(f"{c['segment']} {c['coverage']:.1%}"
                               f"（平均宽 {c['mean_width_h']:.2f} h）" for c in cov)
                    + "。覆盖率过高、区间偏宽，只作风险提示，不是严格置信区间。")
            doc.add_paragraph(
                "误差**分段报告**的原因：该数据集的退化集中爆发在寿命最后几个百分点"
                "（前 95% 平坦），单一 MAE 会把「中前期几乎无信息」与「末期可判断」"
                "混成一个数字，无法说明该预测何时可信。")
    else:
        doc.add_paragraph("未包含模型指标。")

    # ---------------- 5. 能力边界
    _heading(doc, SECTIONS[4])
    if include_boundary:
        for line in [
            "【诊断】模型仅在 CWRU 12 kHz 驱动端 DE 通道、载荷 0~3 HP"
            "（转速约 1719~1798 rpm）的数据上训练与验证。喂入其他采样率（如 48 kHz）、"
            "其他测点（如风扇端 FE，本项目不使用）或工况超出 0~3 HP 时，软件会给出提示，但结论不保证正确。",
            "【单通道数据】文件若缺少转速字段，软件按 CWRU 12 kHz 约定假定采样率；"
            "若数据实际来自其他采样率，包络谱与特征频率都会随之变化，结论不适用。",
            "【外圈严重度】数据集中外圈故障没有 0.028 英寸样本，推理时该类别被屏蔽"
            "并附说明，避免输出没有样本支撑的答案。",
            "【严重度判定】以外圈为例，不同缺陷位置（负荷区 @6 / 正交 @3 / 对侧 @12）"
            "的振动特征不同，软件输出的是统计上最可能的尺寸，不等于实测缺陷尺寸。",
            "【寿命预测】PRONOSTIA 轴承的退化集中爆发在寿命最后几个百分点，"
            "在此之前健康指标接近平坦，此时剩余寿命预测主要反映训练轴承的寿命先验，"
            "软件会标注「平台期」。请以预警等级与退化趋势为主要依据。",
            "【包络谱】报告 §C2 已实测某特征频率（71.9 Hz）在正常与滚动体故障状态下"
            "同时存在，属试验台共模成分。因此包络谱页用于**机理参考与可视化**，"
            "不作为单一判据；但在多特征 + 学习模型的组合下，频域特征仍是有效输入"
            "（实测单独使用频域 7 维即可达到类型准确率 0.9960）。",
        ]:
            doc.add_paragraph(line, style="List Bullet")
    else:
        doc.add_paragraph("未包含能力边界说明。")

    doc.add_paragraph()
    p = doc.add_paragraph("本报告由软件自动生成，结论的可信区间与适用范围见第 5 节。")
    p.runs[0].font.size = Pt(9)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path
