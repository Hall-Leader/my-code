"""构建 PRONOSTIA 健康指标（HI）并检验其可用性。

产出三件事：
1. 每个训练轴承的 HI 曲线（RMS/峭度融合），落盘到 data/processed/hi_learning.npz；
2. **单调性报告** —— 单调性差的轴承不能拿来做 RUL 外推，必须点名，不能糊过去；
3. **可复现性检查** —— 同一轴承跑两次，序列必须逐位一致（RUL 数字的地基）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import PRONOSTIA_FULL_TEST, PRONOSTIA_LEARNING, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from bfda.data.pronostia import BearingRun, iter_runs  # noqa: E402
from bfda_models.health import build_hi  # noqa: E402

SMOOTH = 15


def report(run: BearingRun, hi) -> dict:
    v = hi.values
    n = v.size
    q = max(1, n // 10)
    early = float(v[:q].mean())
    late = float(v[-q:].mean())
    rise = early - late if early >= late else late - early
    mono = hi.monotonicity()
    # 退化方向：HI 定义为"越健康越高"，故正常退化应下降
    direction = "下降" if late < early else "上升"
    return {
        "bearing": run.name,
        "condition": run.condition,
        "n_samples": n,
        "duration_h": round(run.duration_s / 3600.0, 2),
        "hi_first10pct": round(early, 4),
        "hi_last10pct": round(late, 4),
        "delta": round(late - early, 4),
        "direction": direction,
        "monotonicity": round(mono, 4),
        "rms_first10pct": round(float(hi.raw["rms_mean"][:q].mean()), 4),
        "rms_last10pct": round(float(hi.raw["rms_mean"][-q:].mean()), 4),
        "rms_first_sample": round(float(hi.raw["rms_mean"][0]), 4),
    }


def main() -> int:
    runs = list(iter_runs(PRONOSTIA_LEARNING))
    print(f"Learning_set 轴承 {len(runs)} 个；HI 融合权重 rms_mean 0.7 + kurt 0.3，"
          f"平滑窗 {SMOOTH}\n")

    print(f"{'轴承':<12} {'样本':>5} {'时长h':>6} {'RMS前10%':>9} {'RMS后10%':>9} "
          f"{'HI前10%':>8} {'HI后10%':>8} {'方向':<5} {'单调性':>7}")
    print("-" * 92)

    results = []
    store: dict[str, np.ndarray] = {}
    t0 = time.time()
    for run in runs:
        t1 = time.time()
        hi = build_hi(run, smooth=SMOOTH)
        r = report(run, hi)
        r["build_seconds"] = round(time.time() - t1, 1)
        results.append(r)

        print(f"{run.name:<12} {hi.n:>5} {r['duration_h']:>6.2f} {r['rms_first10pct']:>9.4f} "
              f"{r['rms_last10pct']:>9.4f} {r['hi_first10pct']:>8.4f} {r['hi_last10pct']:>8.4f} "
              f"{r['direction']:<5} {r['monotonicity']:>7.4f}")

        store[f"hi__{run.name}"] = hi.values.astype(np.float32)
        store[f"rms__{run.name}"] = hi.raw["rms_mean"].astype(np.float32)
        store[f"kurt__{run.name}"] = hi.raw["kurt_h"].astype(np.float32)

    print("-" * 92)
    print(f"总耗时 {time.time() - t0:.1f}s\n")

    # ---- 可复现性检查 ----
    print("=== 可复现性检查（同一轴承重算一次，逐位比对）===")
    probe = runs[0]
    a = build_hi(probe, smooth=SMOOTH).values
    b = build_hi(probe, smooth=SMOOTH).values
    same = bool(np.array_equal(a, b))
    max_diff = float(np.abs(a - b).max()) if a.shape == b.shape else float("nan")
    print(f"{probe.name}: 逐位一致={same}  最大差={max_diff:.3e}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = PROCESSED_DIR / "hi_learning.npz"
    np.savez_compressed(out_npz, **store)
    print(f"HI 序列 -> {out_npz}  ({out_npz.stat().st_size / 1048576:.2f} MB)")

    good = [r for r in results if r["monotonicity"] >= 0.8 and r["direction"] == "下降"]
    print(f"\n单调性达标（≥0.8 且方向为下降）的轴承：{len(good)}/{len(results)}"
          f" -> {[r['bearing'] for r in good]}")
    weak = [r["bearing"] for r in results if r not in good]
    if weak:
        print(f"不达标：{weak}  （这些轴承的 HI 不能直接用于 RUL 外推）")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REPORTS_DIR / "hi_report.json"
    out_json.write_text(json.dumps({
        "smooth": SMOOTH,
        "weights": {"rms_mean": 0.7, "kurt_h": 0.3},
        "reproducible": same,
        "max_diff_recompute": max_diff,
        "bearings": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
