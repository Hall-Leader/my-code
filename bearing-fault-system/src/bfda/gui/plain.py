# -*- coding: utf-8 -*-
"""把技术结论翻译成**大白话**，供界面首屏卡片使用。

为什么单独一个模块：界面上原来是把 `verdict` 字典逐条打印的
（`state: OR`、`state_confidence: 0.9908`、`state_path: CNN`），
对不懂振动诊断的人完全读不出"所以呢？"。

这里只做**呈现层**翻译，不改任何判定逻辑 —— 诊断结论仍然完全来自模型与规则。
"""

from __future__ import annotations

from ..labels import state_of_label  # noqa: F401  （保持与判定层的标签口径一致）

# (类型, 尺寸) → 一句话的故障描述。尺寸用 labels.size_of_label 的口径。
STATE_TITLE = {
    "Normal": "正常",
    "IR": "内圈故障",
    "OR": "外圈故障",
    "Ball": "滚动体故障",
}

# 尺寸 → 严重程度（这是**故障尺寸**，不是损坏百分比；英寸）
SEVERITY = {
    "0.007 in": ("轻微", "早期损伤，通常还没到必须停机的地步"),
    "0.014 in": ("中等", "损伤在扩散，建议加密监测并准备备件"),
    "0.021 in": ("较重", "损伤已明显，建议尽快安排检修"),
    "0.028 in": ("严重", "损伤较大，应优先处理"),
}

# 建议（按类型）
ADVICE = {
    "Normal": "轴承当前没有明显故障特征，按原计划巡检即可。",
    "IR": "内圈出现故障特征，建议缩短巡检周期、关注振动总量是否继续上升。",
    "OR": "外圈出现故障特征，外圈承受载荷较大，建议尽快安排检查润滑与安装状态。",
    "Ball": "滚动体出现故障特征，这类损伤发展通常较快，建议优先复查。",
}


def confidence_pct(conf: float) -> str:
    """显示最终路径的模型置信度，避免舍入后显示为 100%。"""
    return "≥99.99%" if conf >= 0.99995 else f"{conf:.2%}"


def _review_note(res) -> str:
    """模型自评的复核提示（来自 `res.uncertainty`）；没有就返回空串。

    为什么单独抽出来：校准后的置信度可能仍然很高，但"两路不一致 / 窗口一致率低 /
    合成熵偏高"这些证据说明**这条数据本身可疑**。这类提示必须能出现在首屏卡片上，
    否则用户只会看那个百分比。
    """

    u = getattr(res, "uncertainty", None) or {}
    if not u.get("review_required"):
        return ""
    reasons = [str(x) for x in (u.get("reasons") or []) if str(x).strip()]
    if not reasons:
        return ""
    return "模型自评：" + "；".join(reasons[:3]) + "，建议复核后再采信。"


def verdict_verdict(res) -> dict:
    """把一条 `DiagnosisResult` 变成一个可直接显示的卡片内容。

    返回：{"level": "ok|warn|bad|unknown", "icon": "✅", "headline": ...,
           "sub": ..., "advice": ..., "confidence": ...}
    """

    v = getattr(res, "verdict", None) or {}
    state = v.get("state")
    size = v.get("size")
    conf = v.get("state_confidence")
    review = _review_note(res)

    # 1) 数据本身有问题（样本不足 / 非有限值 / 超适用范围）—— 优先说清"没结论"
    if state is None:
        reason = v.get("reason") or "数据不足以给出诊断结论"
        return {
            "level": "unknown", "icon": "❓", "headline": "无法给出结论",
            "sub": str(reason),
            "advice": "请确认文件是驱动端（DE）振动数据、采样率正确、点数充足（至少 4096 点），"
                      "或换一个文件再试。",
            "confidence": "无法判断",
            "review": bool(review),
        }

    title = STATE_TITLE.get(str(state), str(state))
    confidence = "模型置信度未知" if conf is None else f"模型置信度 {confidence_pct(conf)}"
    if review:
        confidence += " · 建议复核"

    if str(state) == "Normal":
        advice = ADVICE["Normal"]
        if review:
            advice = "正常结论，但" + review
        return {
            "level": "ok", "icon": "✅", "headline": f"{title}：没有明显故障",
            "sub": "振动特征与正常轴承一致。" if not review else "振动特征与正常轴承一致，但模型对这条数据不够确定。",
            "advice": advice,
            "confidence": confidence,
            "review": bool(review),
        }

    sev, sev_desc = SEVERITY.get(str(size), ("未知", "故障程度无法判断"))
    level = "bad" if sev in ("较重", "严重") else "warn"
    icon = "⛔" if level == "bad" else "⚠️"
    size_txt = f"，故障尺寸 {size}" if size else ""
    # ★ 把握低时不要把"检修"说得像定论：结论本身可能是误判，
    #   低置信度一律先要求复核，再谈处理动作。
    if conf is not None and float(conf) < 0.70:
        advice = (f"结论把握偏低（{confidence_pct(float(conf))}），**先复核**："
                  f"换个时间段的数据、或对比同位置其他测点再看一次。"
                  f"确认之前不建议直接停机检修。")
    elif review:
        advice = f"{review}确认之前不建议直接停机检修。"
    else:
        advice = ADVICE.get(str(state), "")
    # 较重/严重的处置建议容易被当成停机依据；补一句离线验证边界，
    # 避免把 14 条测试记录上的统计结论直接外推到现场。
    if level == "bad" and "复核" not in advice:
        advice += "该结论来自 14 条离线测试记录，需结合现场振动趋势与工况复核。"
    return {
        "level": level, "icon": icon,
        "headline": f"{title}（{sev}）",
        "sub": f"{sev_desc}{size_txt}。",
        "advice": advice,
        "confidence": confidence,
        "review": bool(review),
    }


def warn_lines(res) -> list[str]:
    """把技术警告翻译成"要不要在意"的一句话清单（只保留对使用者有意义的）。"""

    out: list[str] = []
    for w in (getattr(res, "warnings", None) or []):
        t = str(w)
        if "超出模型训练区间" in t or "超出适用范围" in t:
            out.append("转速超出模型训练范围，结论仅供参考 —— 模型只在 1719~1797 rpm 附近验证过。")
        elif "非有效数值" in t or "NaN" in t:
            out.append("数据里有缺失或异常数值，这条结论不可用。")
        elif "不是一个窗口" in t or "不足" in t:
            out.append("数据点数太少，无法做完整分析。")
        elif "采样率" in t:
            out.append("采样率与模型要求不一致，结论可能偏差。")
        else:
            out.append(t)
    return out
