"""HI 特征品质评估 —— 在**无未来信息泄漏**的前提下比较候选特征。

两个纠错（前一轮实测暴露的）：
1. **归一化泄漏**：之前用整条寿命的 max 做 min-max，线上不可能知道全局最大值。
   改成**因果归一化**：HI(t) = f(x(t)) / f(x(前 5% 基线窗口))，只用过去的信息。
2. **单一 RMS 不够**：PRONOSTIA 多数轴承前 95% 寿命 RMS 几乎不变、末期暴涨，
   需要比较冲击类特征（kurt / peak / crest）是否更早抬头。

评估口径（都只看已发生的样本）：
- monotonicity：|Spearman(时间, HI)|
- trend_strength：末 10% 与基线之比（越大越说明特征确实在抬头）
- early_warning：HI 首次持续超过基线 1.5× 的寿命位置（越早越有价值）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import PRONOSTIA_LEARNING, REPORTS_DIR  # noqa: E402
from bfda.data.pronostia import iter_runs, load_signal_series  # noqa: E402

BASELINE_FRAC = 0.05      # 基线窗：寿命前 5%
WARN_RATIO = 1.5          # 预警阈值：超过基线 1.5 倍
WARN_PERSIST = 5          # 需连续 5 个采样点


def feature_series(signals: np.ndarray) -> dict[str, np.ndarray]:
    """全部特征都只依赖单次采样（无跨样本信息），保证因果。"""

    h = signals[:, :, 0].astype(np.float64)
    v = signals[:, :, 1].astype(np.float64)

    def rms(x: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(x**2, axis=1))

    def peak(x: np.ndarray) -> np.ndarray:
        return np.max(np.abs(x), axis=1)

    def p2p(x: np.ndarray) -> np.ndarray:
        return np.max(x, axis=1) - np.min(x, axis=1)

    def kurt(x: np.ndarray) -> np.ndarray:
        return np.array([kurtosis(x[i], fisher=True, bias=False) for i in range(x.shape[0])])

    rms_h, rms_v = rms(h), rms(v)
    peak_h = peak(h)
    kurt_h, kurt_v = kurt(h), kurt(v)

    return {
        "rms_h": rms_h,
        "rms_v": rms_v,
        "rms_mean": 0.5 * (rms_h + rms_v),
        "peak_h": peak_h,
        "p2p_h": p2p(h),
        "crest_h": peak_h / np.maximum(rms_h, 1e-12),
        "kurt_h": kurt_h,
        "kurt_v": kurt_v,
        "rms_x_kurt": rms_h * np.maximum(kurt_h, 0.0) ** 0.5,
    }


def causal_normalize(x: np.ndarray, frac: float = BASELINE_FRAC) -> np.ndarray:
    """因果归一化：用寿命最前段的基线中位数去除，只看得到过去。"""

    k = max(1, int(x.size * frac))
    base = float(np.median(x[:k]))
    base = base if abs(base) > 1e-12 else 1.0
    return x / base


def early_warning_index(hi: np.ndarray, ratio: float = WARN_RATIO, persist: int = WARN_PERSIST) -> float | None:
    """返回首次"连续 persist 点超过 ratio 倍"的寿命位置（0~1），未触发则 None。"""

    over = hi >= ratio
    run = 0
    for i, flag in enumerate(over):
        run = run + 1 if flag else 0
        if run >= persist:
            return (i - persist + 1) / hi.size
    return None


def main() -> int:
    runs = list(iter_runs(PRONOSTIA_LEARNING))
    names: list[str] = []
    table: dict[str, dict[str, dict]] = {}

    for run in runs:
        sig = load_signal_series(run)
        feats = feature_series(sig)
        per_feat: dict[str, dict] = {}
        for fname, series in feats.items():
            hi = causal_normalize(series)
            rho, _ = spearmanr(np.arange(hi.size), hi)
            q = max(1, hi.size // 10)
            base = float(np.median(hi[: max(1, int(hi.size * BASELINE_FRAC))]))
            tail = float(np.median(hi[-q:]))
            per_feat[fname] = {
                "monotonicity": round(float(abs(rho)), 4),
                "tail_ratio": round(tail / base, 3),
                "early_warning_at": early_warning_index(hi),
                "max_ratio": round(float(np.max(hi)), 2),
            }
        table[run.name] = per_feat
        names.append(run.name)

    feat_names = list(table[names[0]].keys())

    print("=== 各特征的单调性 |rho|（因果归一化）===")
    head = f"{'特征':<12}" + "".join(f"{n.replace('Bearing', 'B'):>9}" for n in names) + f"{'均值':>9}"
    print(head)
    print("-" * len(head))
    ranking = []
    for f in feat_names:
        vals = [table[n][f]["monotonicity"] for n in names]
        ranking.append((float(np.mean(vals)), f))
        print(f"{f:<12}" + "".join(f"{v:>9.3f}" for v in vals) + f"{np.mean(vals):>9.3f}")

    print("\n=== 末 10% / 基线 的放大倍数 ===")
    print(head)
    print("-" * len(head))
    for f in feat_names:
        vals = [table[n][f]["tail_ratio"] for n in names]
        print(f"{f:<12}" + "".join(f"{v:>9.2f}" for v in vals) + f"{np.mean(vals):>9.2f}")

    print("\n=== 首次越过基线 1.5× 的寿命位置（越早越有价值，None=从未触发）===")
    print(head)
    print("-" * len(head))
    for f in feat_names:
        cells = []
        for n in names:
            v = table[n][f]["early_warning_at"]
            cells.append("     None" if v is None else f"{v * 100:>8.1f}%")
        print(f"{f:<12}" + "".join(f"{c:>9}" for c in cells))

    ranking.sort(reverse=True)
    print("\n按单调性均值排序：")
    for score, f in ranking:
        print(f"   {f:<12} {score:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "hi_feature_quality.json"
    out.write_text(json.dumps({
        "baseline_frac": BASELINE_FRAC, "warn_ratio": WARN_RATIO, "warn_persist": WARN_PERSIST,
        "normalization": "causal: x / median(x[:5%])",
        "table": table,
        "ranking_by_mean_monotonicity": [{"feature": f, "score": s} for s, f in ranking],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
