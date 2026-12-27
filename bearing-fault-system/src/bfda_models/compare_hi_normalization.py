"""HI 归一化口径对照：**因果基线比值** vs **全寿命 min-max**（决策记录 §G4 的收尾验证）。

为什么要跑这张对照表：
    旧 `build_hi()` 用整条寿命的 max 做 min-max —— 线上跑到第 10 个采样点时，
    那个 max 还不存在。这不只是"学术上不严谨"：它会让不同轴承、不同截断长度的
    HI 落在不同尺度上，RUL 外推的阈值就没有可比性（§C5 已认账的 agent 自身错误）。
    本脚本把两种口径在同一批数据上并排算，用**单调性**与**各档首次触发位置**量化差别，
    而不是靠嘴说"改了更好"。

产出：
    reports/hi_normalization_compare.json   两种口径的逐轴承指标与预警触发位置
    data/processed/hi_learning_causal.npz   因果口径的 HI 曲线（交付与画图用）

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.compare_hi_normalization
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from bfda.config import PRONOSTIA_LEARNING, PROCESSED_DIR, REPORTS_DIR
from bfda.data.pronostia import iter_runs
from .health import (
    BASELINE_FRAC,
    DEFAULT_LEVELS,
    build_hi,
    causal_normalize,
    component_series,
    warning_report,
)
from bfda.data.pronostia import load_signal_series


def _minmax(v: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(v)), float(np.max(v))
    span = hi - lo
    return np.zeros_like(v) if span <= 1e-12 else (v - lo) / span


def build_hi_minmax(run, weights=None, smooth: int = 1):
    """旧口径：全寿命 min-max 融合（保留在这里**只为了对照**，不要用于交付）。"""

    weights = weights or {"rms_mean": 0.7, "kurt_h": 0.3}
    comps = component_series(load_signal_series(run))
    fused = np.zeros_like(comps["rms_mean"], dtype=np.float64)
    for name, w in weights.items():
        fused += w * _minmax(comps[name])
    if smooth > 1:
        fused = np.convolve(fused, np.ones(smooth) / smooth, mode="same")
    return fused


def _monotonicity(v: np.ndarray) -> float:
    from scipy.stats import spearmanr

    rho, _ = spearmanr(np.arange(v.size), v)
    return float(abs(rho)) if np.isfinite(rho) else 0.0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    runs = list(iter_runs(PRONOSTIA_LEARNING))
    if not runs:
        print(f"!! 没有找到 PRONOSTIA 训练轴承：{PRONOSTIA_LEARNING}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    curves: dict[str, np.ndarray] = {}

    print(f"因果归一化基线窗口 = 寿命前 {BASELINE_FRAC:.0%}；平滑窗 = 1（不平滑）\n")
    print(f"{'轴承':10s} {'采样':>5s} {'时长h':>7s} | {'单调性 causal':>13s} {'单调性 minmax':>13s}"
          f" | {'预警档首触发(因果)':>18s} {'(minmax)':>10s}")
    for run in runs:
        hi = build_hi(run, smooth=1)
        v_causal = hi.values
        v_minmax = build_hi_minmax(run, smooth=1)

        rep_c = warning_report(v_causal, hi.meta["duration_h"], DEFAULT_LEVELS)
        rep_m = warning_report(v_minmax, hi.meta["duration_h"], DEFAULT_LEVELS)
        pct_c = rep_c["levels"]["预警"]["first_pct"]
        pct_m = rep_m["levels"]["预警"]["first_pct"]

        rows.append({
            "bearing": run.name,
            "condition": run.condition,
            "n_samples": hi.n,
            "duration_h": round(hi.meta["duration_h"], 4),
            "monotonicity_causal": round(_monotonicity(v_causal), 4),
            "monotonicity_minmax": round(_monotonicity(v_minmax), 4),
            "hi_first10pct_causal": round(float(np.median(v_causal[: max(1, hi.n // 10)])), 4),
            "hi_last10pct_causal": round(float(np.median(v_causal[-max(1, hi.n // 10):])), 4),
            "warn_first_pct_causal": pct_c,
            "warn_first_pct_minmax": pct_m,
            "warning_levels_causal": rep_c["levels"],
            "normalization": hi.meta["normalization"],
        })
        curves[run.name] = v_causal.astype(np.float32)
        print(f"{run.name:10s} {hi.n:5d} {hi.meta['duration_h']:7.2f} | "
              f"{_monotonicity(v_causal):13.4f} {_monotonicity(v_minmax):13.4f} | "
              f"{str(pct_c):>18s} {str(pct_m):>10s}")

    mono_c = float(np.mean([r["monotonicity_causal"] for r in rows]))
    mono_m = float(np.mean([r["monotonicity_minmax"] for r in rows]))
    print(f"\n单调性均值：因果 {mono_c:.4f} vs min-max {mono_m:.4f}")

    late_c = [r["warn_first_pct_causal"] for r in rows if r["warn_first_pct_causal"] is not None]
    print(f"预警档首触发位置（因果）：{[f'{p}%' for p in late_c]}")
    print("  说明：位置很小 = 一开机就报（该档无区分力）；接近 100% = 报得太晚。")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "baseline_frac": BASELINE_FRAC,
        "levels": [{"name": n, "threshold": t} for n, t in DEFAULT_LEVELS],
        "monotonicity_mean_causal": round(mono_c, 4),
        "monotonicity_mean_minmax": round(mono_m, 4),
        "bearings": rows,
        "note": "因果口径 HI = f(x) / median(f(x[:5%]))；min-max 口径仅为对照，不用于交付。",
    }
    jp = REPORTS_DIR / "hi_normalization_compare.json"
    jp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(PROCESSED_DIR / "hi_learning_causal.npz", **curves)
    print(f"\n写出：{jp}")
    print(f"写出：{PROCESSED_DIR / 'hi_learning_causal.npz'}（{len(curves)} 条因果 HI 曲线）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
