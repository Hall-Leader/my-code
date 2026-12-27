"""HI 口径变体实验：找出**真正可用**的预警口径（回应 §C4 与阈值扫描的否定结论）。

阈值扫描的结论是硬的：因果基线比值 HI 在 6 个轴承上全部于寿命 0.05%~24% 越界，
按"倍数基线"定档无区分力。原因有两条，必须分开解决：

    原因 A｜**尖峰**：峭度类分量单次采样就能飙到 20~320 倍（§C4），
            一次孤立尖峰就把整条曲线的最小值抬到门槛之上（触发后保持率仅 0.16~0.84 可证）。
    原因 B｜**尺度**：相对基线倍数对"基线本身估得准不准"极敏感；
            前 5% 窗口的中位数稍有偏差，整条曲线的零点就偏了。

对策是一组组合拳，本脚本逐个量化：
    V1 基线比值 + 滑动中值（窗 15/51）
    V2 RMS 单分量（不用峭度）
    V3 **基线 MAD 标准化**：z(t) = (f(t) − med_base) / (1.4826·MAD_base)
    V4 V3 + 滑动中值
    V5 V3 + **持续性判据**（连续 K 点越界才算触发，专治尖峰）

评判口径（每个变体扫一组门槛）：
    * **首次触发位置**（占寿命 %）：太早 = 健康段误报，太晚 = 没价值；
    * **健康段报警率**：寿命前 50% 内发生触发的轴承占比 —— 越小越好；
    * **末期检出率**：寿命后 20% 内必触发的轴承占比 —— 越大越好。
真正的目标不是"最早触发"，而是**健康段不响、退化段必响**。

产出：reports/hi_variant_experiment.json
用法：PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.experiment_hi_variants
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from bfda.config import PRONOSTIA_LEARNING, REPORTS_DIR
from bfda.data.pronostia import iter_runs, load_signal_series
from .health import component_series, first_crossing

BASELINE_FRAC = 0.05
MAD_K = 1.4826          # 正态分布下 MAD -> σ 的一致估计常数
Z_THRESHOLDS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0)
PERSIST_K = 5           # 持续性判据：连续 5 点越界


@dataclass
class Variant:
    name: str
    values: dict[str, np.ndarray]   # bearing -> 指标序列（越大越坏）
    note: str


def _rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x ** 2, axis=1)).astype(np.float64)


def _med(v: np.ndarray, w: int) -> np.ndarray:
    return median_filter(v, size=w, mode="nearest")


def _z_mad(v: np.ndarray, frac: float = BASELINE_FRAC) -> np.ndarray:
    """基线 MAD 标准化：z(t) = (v(t) − med_base) / (1.4826·MAD_base)。"""

    k = max(1, int(v.size * frac))
    base = v[:k]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    scale = MAD_K * mad if mad > 1e-12 else float(np.std(base))
    if scale < 1e-12:
        scale = 1.0
    return (v - med) / scale


def _persist_crossing(v: np.ndarray, thr: float, k: int = PERSIST_K) -> int | None:
    """连续 k 点都在门槛以上时，记**第一次越界的位置**为触发点。"""

    above = v >= thr
    if not above.any():
        return None
    run = np.convolve(above.astype(np.int64), np.ones(k, dtype=np.int64), mode="valid")
    hits = np.flatnonzero(run == k)
    if hits.size == 0:
        return None
    return int(hits[0])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    runs = list(iter_runs(PRONOSTIA_LEARNING))
    if not runs:
        print("!! 找不到 PRONOSTIA 训练轴承", file=sys.stderr)
        return 1

    comp: dict[str, dict[str, np.ndarray]] = {}
    for r in runs:
        comp[r.name] = component_series(load_signal_series(r))
        print(f"读取 {r.name:10s} 采样 {comp[r.name]['rms_h'].size}")

    variants: list[Variant] = []

    # V1：基线比值 + 滑动中值
    for w in (15, 51):
        vals = {}
        for name, c in comp.items():
            fused = 0.7 * (c["rms_mean"] / np.median(c["rms_mean"][: max(1, int(c["rms_mean"].size * BASELINE_FRAC))])) \
                  + 0.3 * (c["kurt_h"] / np.median(np.abs(c["kurt_h"][: max(1, int(c["kurt_h"].size * BASELINE_FRAC))])))
            vals[name] = _med(fused, w)
        variants.append(Variant(f"V1 基线比值+中值{w}", vals, "融合比值，滑动中值消尖峰"))

    # V2：RMS 单分量基线比值
    vals = {}
    for name, c in comp.items():
        v = c["rms_mean"]
        vals[name] = v / np.median(v[: max(1, int(v.size * BASELINE_FRAC))])
    variants.append(Variant("V2 RMS单分量比值", vals, "去掉峭度，只用能量类"))

    # V3：基线 MAD 标准化（RMS 通道）
    vals = {}
    for name, c in comp.items():
        vals[name] = _z_mad(c["rms_h"])
    variants.append(Variant("V3 RMS的MAD-z", vals, "对基线尺度不敏感"))

    # V4：V3 + 滑动中值
    vals = {}
    for name, c in comp.items():
        vals[name] = _med(_z_mad(c["rms_h"]), 51)
    variants.append(Variant("V4 RMS的MAD-z+中值51", vals, "先消尖峰再标准差"))

    # V5a：峭度的 MAD-z（对照：看峭度单用行不行）
    vals = {}
    for name, c in comp.items():
        vals[name] = _z_mad(c["kurt_h"])
    variants.append(Variant("V5 峭度的MAD-z", vals, "冲击类单用（对照）"))

    # V5b：RMS+峭度 双 MAD-z 融合
    vals = {}
    for name, c in comp.items():
        vals[name] = 0.7 * _z_mad(c["rms_h"]) + 0.3 * np.clip(_z_mad(c["kurt_h"]), -5, 30)
    variants.append(Variant("V6 RMS+峭度双MAD-z", vals, "能量+冲击，峭度截顶"))

    results: list[dict] = []
    for v in variants:
        row = {"variant": v.name, "note": v.note, "thresholds": []}
        for thr in Z_THRESHOLDS:
            pcts: list[float | None] = []
            for name, series in v.values.items():
                pos = _persist_crossing(series, thr)
                pcts.append(None if pos is None else 100.0 * pos / max(series.size - 1, 1))
            never = sum(1 for p in pcts if p is None)
            early = sum(1 for p in pcts if p is not None and p <= 50.0)
            late_hit = sum(1 for p in pcts if p is not None and p >= 80.0)
            row["thresholds"].append({
                "threshold": thr,
                "n_bearings": len(pcts),
                "never_crossed": never,
                "early_alarm_records": early,       # 寿命前 50% 就响 = 误报
                "late_detected_records": late_hit,  # 寿命后 20% 才响 = 太晚
                "first_pct": [None if p is None else round(p, 2) for p in pcts],
            })
        results.append(row)

    print()
    for row in results:
        print(f"--- {row['variant']}（{row['note']}）---")
        for t in row["thresholds"]:
            if t["never_crossed"] == t["n_bearings"]:
                print(f"    z>={t['threshold']:5.1f}  从不触发（门槛过高）")
                continue
            print(f"    z>={t['threshold']:5.1f}  "
                  f"从未触发 {t['never_crossed']}/{t['n_bearings']}  "
                  f"健康段(≤50%)报警 {t['early_alarm_records']}  "
                  f"末期(≥80%)检出 {t['late_detected_records']}  "
                  f"首触发位置={t['first_pct']}")
        print()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "hi_variant_experiment.json"
    out.write_text(json.dumps({
        "baseline_frac": BASELINE_FRAC, "mad_k": MAD_K, "persist_k": PERSIST_K,
        "selection_rule": "健康段(寿命前50%)不触发 且 末期(寿命后20%)必触发，才算可用口径",
        "variants": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
