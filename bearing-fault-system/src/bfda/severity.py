"""模糊严重度分级：用可读规则交叉校验「故障有多严重」。

为什么加这一层（而不是替换随机森林）：
    尺寸（0.007/0.014/0.021 in）是**离散**的，而"严重程度"在人眼里是渐变的。
    随机森林给的是概率最高的那一档，但没有"峭度很高、峰值因子中等"这种可读依据。
    这里用 4 个物理意义明确的量（峭度、峰值因子、RMS、与预测类型对应的故障频率比）
    做 Mamdani 模糊推理，输出 轻微/中等/较重 + 触发规则。

定位（重要）：
    **不改最终结论**。它只在结论备注里多给一条独立判断，
    与随机森林的尺寸档交叉校验；两者差两档以上时提示"建议复核"。
    这样既增加了可解释性，又不会用一个手工规则去覆盖数据训练出来的模型。

输入的量纲处理：
    用 `handcrafted_features.json` 里的训练集均值/标准差做 z-score，
    阈值因此是"相对训练集有多异常"，而不是拍脑袋的绝对值。
"""

from __future__ import annotations

import math

import numpy as np

# 尺寸 → 口语严重度（与 gui/plain.py 的口径一致）
SIZE_LEVEL = {
    "0.007 in": "轻微",
    "0.014 in": "中等",
    "0.021 in": "较重",
    "0.028 in": "严重",
}
LEVELS = ("轻微", "中等", "较重", "严重")
# 模糊规则的后件中心（0~1 的严重度分数）
_CENTERS = {"轻微": 0.2, "中等": 0.5, "较重": 0.85}

# 4 个特征在 18 维里的下标（与 bfda.features.FEATURE_NAMES 对应）
_IDX = {"kurtosis": 5, "crest": 7, "rms": 2, "bpfo": 14, "bpfi": 15, "bsf": 16}
_STATE_RATIO = {"OR": "bpfo", "IR": "bpfi", "Ball": "bsf"}


def _tri(z: float, a: float, b: float, c: float) -> float:
    """三角隶属函数：z=a/c 处为 0，z=b 处为 1。"""

    if z <= a or z >= c:
        return 0.0
    if z == b:
        return 1.0
    if z < b:
        return (z - a) / max(b - a, 1e-9)
    return (c - z) / max(c - b, 1e-9)


def _low(z: float) -> float:
    """偏低：z<=-0.2 完全隶属，z>=0.8 完全不隶属。"""

    if z <= -0.2:
        return 1.0
    if z >= 0.8:
        return 0.0
    return (0.8 - z) / 1.0


def _mid(z: float) -> float:
    return _tri(z, 0.2, 1.2, 2.6)


def _high(z: float) -> float:
    """偏高：z<=0.8 完全不隶属，z>=2.0 完全隶属。"""

    if z <= 0.8:
        return 0.0
    if z >= 2.0:
        return 1.0
    return (z - 0.8) / 1.2


def _z(value: float, mu: float, sd: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return (value - mu) / (sd if sd > 1e-12 else 1.0)


def size_level(size_label: str | None) -> str | None:
    return SIZE_LEVEL.get(str(size_label)) if size_label else None


def assess(features: np.ndarray, feature_meta: dict, *,
           state: str | None, size_label: str | None) -> dict:
    """对**一条记录**（18 维特征已按窗口平均）做模糊严重度评估。

    参数：
        features      : (18,) 窗口平均后的特征向量
        feature_meta  : handcrafted_features.json（含 feature_names/mean/std）
        state         : 最终类型（Normal/IR/OR/Ball），用于选故障频率比
        size_label    : 最终尺寸标签（"0.021 in" 等），用于交叉校验

    返回 dict，字段见模块说明；**任何异常都退化为 available=False**，
    不能因为一个解释层把诊断主流程搞崩。
    """

    out = {
        "available": False,
        "level": None,
        "score": None,
        "size_level": size_level(size_label),
        "agreement": None,
        "rules": [],
        "memberships": {},
        "note": "",
    }
    try:
        if not state or state == "Normal":
            out["note"] = "正常状态不评估故障严重度"
            return out
        if size_label and size_label not in SIZE_LEVEL:
            size_label = None
            out["size_level"] = None

        names = list(feature_meta.get("feature_names") or [])
        mu = np.asarray(feature_meta.get("mean"), dtype=np.float64)
        sd = np.asarray(feature_meta.get("std"), dtype=np.float64)
        f = np.asarray(features, dtype=np.float64).ravel()
        if names and len(names) == f.size:
            idx = {n: i for i, n in enumerate(names)}
            get = lambda k: f[idx[k]] if k in idx else float("nan")  # noqa: E731
            getm = lambda k: (mu[idx[k]] if k in idx and idx[k] < mu.size else 0.0,
                              sd[idx[k]] if k in idx and idx[k] < sd.size else 1.0)  # noqa: E731
        else:
            get = lambda k: f[_IDX[k]] if _IDX[k] < f.size else float("nan")  # noqa: E731
            getm = lambda k: (float(mu[_IDX[k]]) if _IDX[k] < mu.size else 0.0,
                              float(sd[_IDX[k]]) if _IDX[k] < sd.size else 1.0)  # noqa: E731

        ratio_key = _STATE_RATIO.get(str(state), "bpfo")
        z = {}
        for key in ("kurtosis", "crest", "rms", ratio_key):
            m, s = getm(key)
            z[key] = _z(float(get(key)), float(m), float(s))
        z_ratio = z[ratio_key]

        # 规则库：(名称, 触发强度, 结论)
        rules = [
            ("峭度高 ∧ 峰值因子高 → 冲击性损伤",
             min(_high(z["kurtosis"]), _high(z["crest"])), "较重"),
            ("峭度中 ∧ 峰值因子中 → 早期冲击",
             min(_mid(z["kurtosis"]), _mid(z["crest"])), "中等"),
            (f"{ratio_key.upper()} 能量比高 ∧ RMS 中 → 特征频率处能量抬升",
             min(_high(z_ratio), _mid(z["rms"])), "较重"),
            ("故障频率比高 ∧ 峭度高 → 故障特征明确",
             min(_high(z_ratio), _high(z["kurtosis"])), "较重"),
            (f"{ratio_key.upper()} 能量比中 ∧ RMS 中 → 轻度能量抬升",
             min(_mid(z_ratio), _mid(z["rms"])), "中等"),
            ("峭度低 ∧ 峰值因子低 ∧ 故障频率比低 → 未见明显冲击",
             min(_low(z["kurtosis"]), _low(z["crest"]), _low(z_ratio)), "轻微"),
            ("RMS 高 → 振动总量偏大（磨损型）",
             _high(z["rms"]) * 0.6, "中等"),
        ]
        fired = [(name, round(float(w), 3), concl) for name, w, concl in rules if w > 0.05]
        fired.sort(key=lambda r: -r[1])

        total_w = sum(w for _, w, _ in fired)
        if total_w <= 1e-9:
            out["note"] = "模糊规则未被触发（特征均在训练集常见范围内）"
            out["memberships"] = {k: {"low": round(_low(v), 3), "mid": round(_mid(v), 3),
                                      "high": round(_high(v), 3)} for k, v in z.items()}
            return out

        score = sum(w * _CENTERS[c] for _, w, c in fired) / total_w
        level = "轻微" if score < 0.35 else ("中等" if score < 0.68 else "较重")

        out.update({
            "available": True,
            "level": level,
            "score": round(float(score), 3),
            "z": {k: round(float(v), 2) for k, v in z.items()},
            "rules": [{"rule": n, "strength": w, "level": c} for n, w, c in fired[:3]],
            "memberships": {k: {"low": round(_low(v), 3), "mid": round(_mid(v), 3),
                                "high": round(_high(v), 3)} for k, v in z.items()},
        })

        sl = out["size_level"]
        if sl:
            d = abs(LEVELS.index(level) - LEVELS.index(sl))
            out["agreement"] = "一致" if d == 0 else ("接近" if d == 1 else "不一致")
            if d == 0:
                out["note"] = f"模糊规则判断为「{level}」，与尺寸档「{sl}」一致"
            elif d == 1:
                out["note"] = f"模糊规则判断为「{level}」，比尺寸档「{sl}」{'重' if LEVELS.index(level) > LEVELS.index(sl) else '轻'}一档"
            else:
                out["note"] = (f"模糊规则判断为「{level}」，与尺寸档「{sl}」相差 {d} 档 —— "
                               f"两条依据不一致，建议复核数据质量或补充测点")
        else:
            out["note"] = f"模糊规则判断为「{level}」（无尺寸档可比）"
        return out
    except Exception as exc:                                     # noqa: BLE001
        out["note"] = f"严重度模糊评估不可用：{type(exc).__name__}"
        return out
