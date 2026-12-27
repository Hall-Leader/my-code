"""概率校准：让「模型说 99%」尽量对应「实际约 99%」。

为什么需要它（这是"正向改进"里性价比最高的一条）：
    神经网络 softmax 输出的"置信度"通常**过度自信** —— 模型说 99% 的样本，
    实际正确率可能只有 90%。本项目界面直接把这个数字展示给用户
    （"非常确定 99%"），一旦它系统性偏高，用户就会过度信任低质量数据。
    温度缩放（temperature scaling）用一个标量 T 把 logits 除以 T 再 softmax：
        T > 1 让分布变平（缓解过度自信），T < 1 让分布变尖。
    它**不改变 argmax**，所以不改变任何结论，只让"把握程度"更诚实。

为什么把 T 拟合放在离线脚本、把 T 存在单独文件里：
    `models/diagnosis_onnx_meta.json` 由导出脚本重写；把校准参数塞进去，
    下次重训/重导出就会被冲掉。单独一份 `models/diagnosis_calibration.json`
    让"模型"和"校准"各自独立更新，推理侧缺文件时自动退化为 T=1。

本模块只依赖 NumPy，推理进程（PyQt5）可以安全导入。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CALIBRATION_FILE = "diagnosis_calibration.json"
_EPS = 1e-12


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """按温度缩放后做 softmax。`temperature<=0` 视为 1（不校准）。"""

    t = float(temperature) if temperature and temperature > 0 else 1.0
    v = np.asarray(logits, dtype=np.float64) / t
    v = v - v.max(axis=-1, keepdims=True)
    e = np.exp(v)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), _EPS)


def temper_probs(probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """对**已经是概率**的输出做温度缩放（用于随机森林）：p^(1/T) 后归一化。

    与 logits 的 softmax(z/T) 是同一件事：若 p = softmax(z)，则
    p^(1/T) 归一化 = softmax(z/T)。
    """

    t = float(temperature) if temperature and temperature > 0 else 1.0
    p = np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0) ** (1.0 / t)
    return p / np.maximum(p.sum(axis=-1, keepdims=True), _EPS)


def _nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], _EPS, 1.0)
    return float(-np.log(p).mean())


def nll_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    return _nll(softmax_logits(logits, temperature), labels)


def nll_probs(probs: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    return _nll(temper_probs(probs, temperature), labels)


def _fit_temperature(score, labels_probs: np.ndarray, labels: np.ndarray,
                     bounds: tuple[float, float] = (0.2, 5.0),
                     n_grid: int = 200) -> float:
    """在 log 尺度上网格搜索 + 局部加密，返回使 NLL 最小的温度。

    不用 scipy：校准要在很小的一维空间里做，网格足够，且推理环境零额外依赖。
    """

    lo, hi = float(bounds[0]), float(bounds[1])
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n_grid))
    best_t, best_v = 1.0, float("inf")
    for t in grid:
        v = score(labels_probs, labels, float(t))
        if v < best_v:
            best_t, best_v = float(t), v
    # 在最优格点附近再细化一轮（±1 个格距，20 个点）
    step = (np.log(hi) - np.log(lo)) / (n_grid - 1)
    fine = np.exp(np.linspace(np.log(best_t) - step, np.log(best_t) + step, 20))
    for t in fine:
        v = score(labels_probs, labels, float(t))
        if v < best_v:
            best_t, best_v = float(t), v
    # ★ 必须**夹回上下界**：不夹的话细化可能越过 lo，拟合出 p^6 这种饱和概率
    #   （实测 RF 会落到 0.196），界面就会显示 100% —— 比不校准更糟。
    return float(min(max(best_t, lo), hi))


def fit_temperature_logits(logits: np.ndarray, labels: np.ndarray,
                           bounds: tuple[float, float] = (0.2, 5.0)) -> float:
    return _fit_temperature(nll_logits, np.asarray(logits), np.asarray(labels), bounds)


def fit_temperature_probs(probs: np.ndarray, labels: np.ndarray,
                          bounds: tuple[float, float] = (0.2, 5.0)) -> float:
    return _fit_temperature(nll_probs, np.asarray(probs), np.asarray(labels), bounds)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    """Expected Calibration Error（期望校准误差）与可靠性表。

    返回 (ece, table)。table 每行：bin、样本数、平均置信度、实际准确率。
    ECE 越小越好；它衡量的是"置信度与正确率的差距"，不是准确率本身。
    """

    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    table = []
    total = len(labels)
    gap = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        n = int(m.sum())
        if n == 0:
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": 0,
                          "confidence": None, "accuracy": None})
            continue
        c = float(conf[m].mean())
        a = float(correct[m].mean())
        gap += (n / total) * abs(c - a)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": n,
                      "confidence": round(c, 4), "accuracy": round(a, 4)})
    return float(gap), table


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """多分类 Brier 分数（越小越好）。"""

    probs = np.asarray(probs, dtype=np.float64)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), np.asarray(labels)] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


DEFAULTS: dict = {
    "cnn_temperature": 1.0,
    "rf_temperature": 1.0,
    "weight_cnn": 0.5,
    "weight_rf": 0.5,
    "fitted": False,
    "note": "未找到校准文件，置信度按原始 softmax 展示（可能过度自信）",
}


def load_calibration(models_dir: Path) -> dict:
    """读取 `diagnosis_calibration.json`；缺失/损坏时返回默认值（不抛异常）。

    为什么不抛：校准只是"让置信度更诚实"，缺了它软件仍应正常出结论；
    硬失败会把一个可选的改进变成新的故障点。
    """

    p = Path(models_dir) / CALIBRATION_FILE
    out = dict(DEFAULTS)
    if not p.exists():
        return out
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                            # noqa: BLE001
        return out
    for k in ("cnn_temperature", "rf_temperature"):
        try:
            v = float(data.get(k, 1.0))
            out[k] = v if v > 0 else 1.0
        except (TypeError, ValueError):
            out[k] = 1.0
    for k in ("weight_cnn", "weight_rf"):
        try:
            out[k] = float(data.get(k, 0.5))
        except (TypeError, ValueError):
            out[k] = 0.5
    w = out["weight_cnn"] + out["weight_rf"]
    if w <= 0:
        out["weight_cnn"] = out["weight_rf"] = 0.5
    else:
        out["weight_cnn"] /= w
        out["weight_rf"] /= w
    out.update({k: v for k, v in data.items()
                if k not in ("cnn_temperature", "rf_temperature",
                             "weight_cnn", "weight_rf")})
    out["fitted"] = bool(data.get("fitted", False))
    return out
