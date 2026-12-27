"""手工特征计算（纯 NumPy，**不依赖 sklearn / torch**）。

为什么单独成一个模块：推理链路上任何一个环节 import torch，GUI 就会崩 ——
实测 PyQt5 先加载 Qt DLL 后再 import torch 会报
`OSError: [WinError 1114] DLL 初始化例程失败 → c10.dll`（Qt 与 torch 不能共存）。

原先这套特征计算写在 `models/train_baselines.py` 里，而那个模块 import 了 sklearn，
于是"算个特征"就把整条 sklearn 依赖拖进成品。这里把**特征定义**与**模型训练**分开：

    训练侧：models/train_baselines.py 仍可 import 本模块，训练脚本照旧
    推理侧：只 import 本模块 + onnxruntime ⇒ 成品不需要 sklearn / torch

特征表与报告 §2.1 / §2.2 对应：时域 11 维 + 频域 7 维 = 18 维。
"""

from __future__ import annotations

import numpy as np

from .config import BEARING
from .signal.fault_freq import characteristic_frequencies

FS_12K = 12_000

# 四档载荷对应转速的中位数（用于把频域特征频率映射到本数据集）
RPM_BY_LOAD = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}

FEATURE_NAMES = [
    "mean", "std", "rms", "peak", "peak2peak", "kurtosis", "skewness",
    "crest", "impulse", "clearance", "shape",
    "spectral_centroid", "msf", "freq_variance",
    "bpfo_ratio", "bpfi_ratio", "bsf_ratio", "ftf_ratio",
]


def _safe(v: np.ndarray) -> np.ndarray:
    return np.where(np.abs(v) > 1e-12, v, 1e-12)


def time_features(x: np.ndarray) -> np.ndarray:
    """时域特征（报告 §2.1 表 3 的 11 项）。x: (n, L)。"""

    mean = x.mean(axis=1)
    std = x.std(axis=1)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.abs(x).max(axis=1)
    p2p = x.max(axis=1) - x.min(axis=1)
    mu = mean[:, None]
    s = np.where(std[:, None] > 1e-12, std[:, None], 1.0)
    kurt = np.mean(((x - mu) / s) ** 4, axis=1)
    skew = np.mean(((x - mu) / s) ** 3, axis=1)
    absmean = np.abs(x).mean(axis=1)
    sqrtmean = np.sqrt(np.abs(x)).mean(axis=1) ** 2
    return np.column_stack([
        mean, std, rms, peak, p2p, kurt, skew,
        peak / _safe(rms), peak / _safe(absmean), peak / _safe(sqrtmean), rms / _safe(absmean),
    ])


def freq_features(x: np.ndarray, fs: float = FS_12K) -> np.ndarray:
    """频域特征：重心 / MSF / 频率方差 + 四个故障特征频率邻域的能量占比。

    特征频率用**四档转速的平均值**算 —— 窗口本身不知道载荷，用标签去选转速就是偷看答案。
    代价是频率分辨率被冲淡（这是基线本来就承受的劣势，如实记录在报告中）。
    """

    n, length = x.shape
    X = np.abs(np.fft.rfft(x * np.hanning(length)[None, :], axis=1))
    f = np.fft.rfftfreq(length, 1.0 / fs)
    tot = X.sum(axis=1) + 1e-12

    fc = (X * f[None, :]).sum(axis=1) / tot
    msf = (X * (f[None, :] ** 2)).sum(axis=1) / tot
    vf = msf - fc ** 2

    cf = characteristic_frequencies(float(np.mean(list(RPM_BY_LOAD.values()))), BEARING)
    ratios = []
    for key in ("BPFO", "BPFI", "BSF", "FTF"):
        center = cf[key]
        band = (f >= center * 0.9) & (f <= center * 1.1)
        ratios.append(X[:, band].sum(axis=1) / tot if band.any() else np.zeros(n))
    return np.column_stack([fc, msf, vf] + ratios)


def build_features(x: np.ndarray, fs: float = FS_12K) -> np.ndarray:
    """x: (n, 1, L) → (n, 18) 特征矩阵。纯 NumPy，无第三方依赖。"""

    flat = x[:, 0, :] if x.ndim == 3 else x
    return np.column_stack([time_features(flat), freq_features(flat, fs)])


def main() -> int:
    """自检：与 train_baselines 里的同名实现逐位对比，确保两者不会悄悄分叉。"""

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rng = np.random.default_rng(0)
    x = rng.standard_normal((32, 1, 4096)).astype(np.float32)

    from bfda_models.train_baselines import build_features as legacy

    a = build_features(x)
    b = legacy(x)
    diff = float(np.max(np.abs(a - b)))
    print(f"特征矩阵形状 {a.shape}，与 train_baselines 实现的最大绝对差 {diff:.3e}")
    print(f"特征名一致性：{FEATURE_NAMES == legacy.__globals__['FEATURE_NAMES']}")
    if diff > 1e-6:
        print("!! 两处实现已分叉，必须同步，否则「离线评估」与「软件推理」用的不是同一套特征")
        return 1
    print("一致 ⇒ 推理侧可以安全地只用本模块（不拖 sklearn/torch）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
