"""PRONOSTIA 健康指标（HI）构造与可复现性检查。

HI 的基本要求（用户看不到但必须有）：
1. **单调性**：随寿命推进应整体下降/上升，否则无法外推 RUL；
2. **可复现**：同一条寿命跑两次结果逐位一致；
3. **可比**：不同轴承的 HI 量纲一致，才能共用同一套阈值。

本模块先用 RMS 出一版"裸指标"，再给出归一化与平滑的 HI，并把单调性量化成
Spearman 相关与单调性指标（Monotonicity），不达标就明说。

报告 §5.3 的 HI 定义（RMS、峭度、特征频率能量占比 → 归一化融合）在这里落地，
但**先只上 RMS + 峭度**，融合权重留到有对照结果之后再定。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kurtosis, spearmanr

from bfda.data.pronostia import BearingRun, load_signal_series


@dataclass
class HealthIndicator:
    """一条寿命的健康指标序列。"""

    bearing: str
    values: np.ndarray
    raw: dict[str, np.ndarray] = field(default_factory=dict)   # 各分量原始序列
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.values.size)

    def monotonicity(self) -> float:
        """|ΔHI| 与推进程度的 Spearman 相关绝对值，∈[0,1]，越大越单调。"""

        rho, _ = spearmanr(np.arange(self.n), self.values)
        return float(abs(rho)) if np.isfinite(rho) else 0.0


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _kurt(x: np.ndarray) -> float:
    return float(kurtosis(x, fisher=True, bias=False))


def component_series(signals: np.ndarray) -> dict[str, np.ndarray]:
    """按采样点计算各分量时间序列。

    signals: (n_samples, 2560, 2)，来自 load_signal_series
    """

    horizon = signals[:, :, 0]
    vertical = signals[:, :, 1]

    rms_h = np.sqrt(np.mean(horizon**2, axis=1))
    rms_v = np.sqrt(np.mean(vertical**2, axis=1))
    kurt_h = np.array([_kurt(horizon[i]) for i in range(horizon.shape[0])])

    return {
        "rms_h": rms_h,
        "rms_v": rms_v,
        "rms_mean": 0.5 * (rms_h + rms_v),
        "kurt_h": kurt_h,
    }


BASELINE_FRAC = 0.05
"""基线窗口 = 寿命最前 5%。因果归一化只允许看这一段。

实测依据（§C4）：退化形态以"前 95% 平坦、最后 5% 暴涨"为主，
因此用最前 5% 估基线既足够稳，又不会把退化段算进基线。
"""


def causal_normalize(x: np.ndarray, frac: float = BASELINE_FRAC) -> np.ndarray:
    """**因果归一化**：HI(t) = f(x(t)) / median(f(x[:frac]))

    为什么必须是这个而不是 min-max：
    min-max 要用整条寿命的 max —— 线上跑到第 10 个采样点时，那个 max 还不存在，
    等于用了未来信息。用基线中位数做分母则只依赖"开机后的头一小段"，
    线上和离线算出来的数字**完全一致**，RUL 数字才有意义（§C5 已认账的 agent 自身错误）。
    """

    n = x.size
    k = max(1, int(n * frac))
    base = float(np.median(x[:k]))
    if abs(base) < 1e-12:
        base = float(np.mean(x[:k])) or 1.0
    return x / base


def build_hi(run: BearingRun, weights: dict[str, float] | None = None,
             smooth: int = 1, max_files: int | None = None,
             baseline_frac: float = BASELINE_FRAC) -> HealthIndicator:
    """构造**因果**健康指标（退化指标，越大越坏）。

    流程：逐分量取基线比值 -> 按权重融合 -> 可选滑动平均。
    默认权重沿用报告 §2.4 的思路（能量类 0.7 + 冲击类 0.3）：`rms_mean 0.7`、`kurt_h 0.3`。

    与旧版的区别（重要）：旧版对整条寿命做 min-max，属未来信息泄漏，
    `reports/hi_report.json` 是那一版产出的；本版改为因果基线比值（决策记录 §G4）。
    """

    weights = weights or {"rms_mean": 0.7, "kurt_h": 0.3}
    signals = load_signal_series(run, max_files=max_files)
    comps = component_series(signals)

    fused = np.zeros_like(comps["rms_mean"], dtype=np.float64)
    for name, w in weights.items():
        fused += w * causal_normalize(comps[name], baseline_frac)

    if smooth > 1:
        kernel = np.ones(smooth) / smooth
        fused = np.convolve(fused, kernel, mode="same")

    hi = HealthIndicator(
        bearing=run.name,
        values=fused,
        raw=comps,
        meta={
            "n_samples": run.n_samples,
            "duration_h": run.duration_s / 3600.0,
            "condition": run.condition,
            "weights": weights,
            "smooth": smooth,
            "normalization": f"causal: f(x) / median(f(x[:{baseline_frac:.0%}]))",
        },
    )
    return hi


DEFAULT_LEVELS: tuple[tuple[str, float], ...] = (
    ("正常", 3.0),
    ("关注", 10.0),
    ("预警", 15.0),
    ("严重", 20.0),
)
"""预警等级阈值，单位是**基线 MAD-z**（不是"相对基线的倍数"）。

⚠️ 这组阈值不是拍脑袋，也不是"倍数"口径 —— 是 `experiment_hi_variants` 实测选出来的：
  * 第一版候选口径（HI 相对基线的倍数，门槛 1.2~20）在 6 个轴承上**全部于寿命
    0.05%~24% 触发**，即"一开机就报"，按倍数定档**没有区分力**（§C4 印证）。
  * 换成"RMS 的基线 MAD-z + 滑动中值 51 + 持续性 5 点"后：
        z≥15 → 健康段(寿命前50%)误报 **0/6**、末期(寿命后20%)检出 5/6
        z≥20 → 健康段误报 **0/6**、末期检出 5/6（触发位置 95.5%~99.0%）
  * 另有一条备选口径（RMS+峭度 双 MAD-z，峭度截顶）在 z≥15 时同样 0/6 误报、5/6 检出，
    触发位置略早（85%~98.8%），留作后续可选。
结论与判据见 `reports/hi_variant_experiment.json`。
"""

SMOOTH_MEDIAN = 51
"""预警通道的滑动中值窗。实测 51 明显优于 15/不滤波（见 variants V1/V4 对比）。"""

PERSIST_K = 5
"""持续性判据：连续 K 点越界才算触发，专治单次尖峰造成的误报。"""

MAD_K = 1.4826
"""正态分布下 MAD → σ 的一致估计常数。"""


def z_mad(values: np.ndarray, frac: float = BASELINE_FRAC) -> np.ndarray:
    """基线 MAD 标准化：z(t) = (f(t) − med_base) / (1.4826 · MAD_base)。

    为什么不用相对倍数：倍数对"基线估得准不准"极敏感，前 5% 窗口的中位数偏一点，
    整条曲线的零点就偏了；MAD 是稳健尺度，实测能把健康段的误报从 6/6 压到 0/6。
    只用寿命前 `frac` 估 med/scale ⇒ 因果，线上与离线一致。
    """

    k = max(1, int(values.size * frac))
    base = values[:k]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    scale = MAD_K * mad if mad > 1e-12 else float(np.std(base))
    if scale < 1e-12:
        scale = 1.0
    return (values - med) / scale


def warning_series(hi: HealthIndicator, smooth: int = SMOOTH_MEDIAN) -> np.ndarray:
    """把健康指标转成**预警通道**（基线 MAD-z + 滑动中值）。

    用 RMS 通道（能量类）而不是融合值：实测融合峭度会让健康段误报升到 2~4/6，
    因为峭度单次采样就能飙到 20~320 倍（§C4）。
    """

    from scipy.ndimage import median_filter

    raw = hi.raw["rms_h"] if "rms_h" in hi.raw else hi.raw["rms_mean"]
    z = z_mad(np.asarray(raw, dtype=np.float64))
    return median_filter(z, size=smooth, mode="nearest") if smooth > 1 else z


def first_crossing(values: np.ndarray, threshold: float) -> int | None:
    """首次越过阈值的下标；从未越界返回 None（不做持续性判断，用于诊断）。"""

    idx = np.flatnonzero(values >= threshold)
    return int(idx[0]) if idx.size else None


def persistent_crossing(values: np.ndarray, threshold: float, k: int = PERSIST_K) -> int | None:
    """**持续性触发**：连续 k 点都在门槛以上，返回首次越界的下标。

    单点尖峰不算触发 —— 这是把健康段误报压到 0/6 的关键之一。
    """

    above = np.asarray(values) >= threshold
    if not above.any():
        return None
    if k <= 1:
        return int(np.flatnonzero(above)[0])
    run = np.convolve(above.astype(np.int64), np.ones(k, dtype=np.int64), mode="valid")
    hits = np.flatnonzero(run == k)
    return int(hits[0]) if hits.size else None


def level_series(values: np.ndarray,
                 levels: tuple[tuple[str, float], ...] = DEFAULT_LEVELS,
                 persist_k: int = PERSIST_K) -> np.ndarray:
    """把预警通道映射成等级标签序列，**与触发判据用同一套持续性规则**。

    等级一旦升上去就不回退（迟滞）。为什么必须这样：单看瞬时值会出现
    "预警"档报了又消失（实测 Bearing3_1：瞬时越界 17 点，但持续的只有 2 点）。
    如果界面上等级来回跳、而报告里说"该档未触发"，就是自相矛盾 —— 一条曲线只能有一个说法。
    """

    vals = np.asarray(values, dtype=np.float64)
    n = vals.size
    # 先算各档的持续性触发点（每档只算一次），再按位置填充 —— 迟滞即"只升不降"
    positions = [(name, persistent_crossing(vals, thr, persist_k)) for name, thr in levels]
    out = np.empty(n, dtype=object)
    for i in range(n):
        label = levels[0][0]
        for name, pos in positions:
            if pos is not None and i >= pos:
                label = name
        out[i] = label
    return out




def warning_report(values: np.ndarray, duration_h: float | None = None,
                   levels: tuple[tuple[str, float], ...] = DEFAULT_LEVELS,
                   persist_k: int = PERSIST_K) -> dict:
    """预警可用性体检：各档位的**持续性**首次触发位置（占寿命百分比）。

    `values` 应当是 `warning_series(hi)` 的输出（基线 MAD-z 空间），不是原始 HI。
    两个数字都要看：
      * `first_pct` 很小（<5%）= 健康段就报，该档位无区分力，应上调阈值；
      * `first_pct` 接近 100% 或 None = 报得太晚/从不报，对提前维修没价值。
    实测标定结果见 `reports/hi_variant_experiment.json`。
    """

    n = int(values.size)
    out: dict = {"n_samples": n, "persist_k": persist_k, "levels": {}}
    for name, thr in levels:
        pos = persistent_crossing(values, thr, persist_k)
        out["levels"][name] = {
            "threshold": thr,
            "first_index": pos,
            "first_pct": None if pos is None else round(100.0 * pos / max(n - 1, 1), 3),
            "first_hour": None if (pos is None or duration_h is None)
            else round(float(duration_h) * pos / max(n - 1, 1), 4),
        }
    return out


