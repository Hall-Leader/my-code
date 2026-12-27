"""预警阈值扫描：给 D18 的"预警等级"定一套**有数据支撑**的档位。

要回答的问题：`DEFAULT_LEVELS` 里 1.5 / 3.0 / 6.0 这三个阈值，用在因果 HI 上
到底能不能"既早报又不误报"？

方法：在 6 个 PRONOSTIA 训练轴承上逐门槛扫，对每个门槛报两个数字 ——
    误报面：各轴承**首次越过门槛的位置（占寿命 %）**。越小 = 越早，越接近 0 越像"一开机就报"。
    稳定性：越过门槛后**是否持续保持**（退化指标回头掉到门槛以下，说明这次触发是噪声）。
判据（写进交付文档的口径，不藏）：
    首次触发位置 < 5%          -> 该门槛"无区分力"（健康段就报），不可作为预警档
    首次触发位置 > 95% 或 None  -> 该门槛"报得太晚"，对提前维修没价值
    中间区间                    -> 可用档位

产出：
    reports/hi_threshold_sweep.json
    reports/hi_threshold_sweep.md      可直接粘进交付文档的表

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.tune_hi_levels
"""

from __future__ import annotations

import json
import sys

import numpy as np

from bfda.config import PRONOSTIA_LEARNING, PROCESSED_DIR, REPORTS_DIR
from bfda.data.pronostia import iter_runs
from .health import build_hi, first_crossing

THRESHOLDS = (1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0)


def _persistence_after_crossing(v: np.ndarray, thr: float, pos: int) -> float:
    """越过门槛之后，序列仍在门槛以上的比例（1.0 = 一路不回头）。"""

    tail = v[pos:]
    return float(np.mean(tail >= thr)) if tail.size else 0.0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    runs = list(iter_runs(PRONOSTIA_LEARNING))
    if not runs:
        print(f"!! 找不到训练轴承：{PRONOSTIA_LEARNING}", file=sys.stderr)
        return 1

    his = {}
    for run in runs:
        # 用与对照实验一致的口径：不平滑，因果归一化
        hi = build_hi(run, smooth=1)
        his[run.name] = hi
        print(f"{run.name:10s} 采样 {hi.n:5d} 时长 {hi.meta['duration_h']:6.2f} h "
              f"归一化口径 {hi.meta['normalization']}")

    table: list[dict] = []
    for thr in THRESHOLDS:
        row = {"threshold": thr, "bearings": {}}
        pcts: list[float] = []
        pers: list[float] = []
        for name, hi in his.items():
            pos = first_crossing(hi.values, thr)
            pct = None if pos is None else round(100.0 * pos / max(hi.n - 1, 1), 3)
            p = None if pos is None else round(_persistence_after_crossing(hi.values, thr, pos), 3)
            row["bearings"][name] = {"first_pct": pct, "persistence": p}
            if pct is not None:
                pcts.append(pct)
            if p is not None:
                pers.append(p)
        row["first_pct_mean"] = round(float(np.mean(pcts)), 3) if pcts else None
        row["first_pct_max"] = round(float(np.max(pcts)), 3) if pcts else None
        row["n_never_crossed"] = sum(1 for v in row["bearings"].values() if v["first_pct"] is None)
        row["persistence_mean"] = round(float(np.mean(pers)), 3) if pers else None
        row["verdict"] = (
            "无区分力（健康段就报）" if row["first_pct_mean"] is not None and row["first_pct_mean"] < 5.0
            else "报得太晚" if (row["first_pct_mean"] is None or row["first_pct_mean"] > 95.0)
            else "可用"
        )
        table.append(row)

    print(f"\n{'门槛':>6s} {'首次触发均值%':>12s} {'最晚%':>8s} {'未触发数':>8s} "
          f"{'触发后保持率':>12s}  判定")
    for r in table:
        print(f"{r['threshold']:6.1f} {str(r['first_pct_mean']):>12s} {str(r['first_pct_max']):>8s} "
              f"{r['n_never_crossed']:8d} {str(r['persistence_mean']):>12s}  {r['verdict']}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "hi_threshold_sweep.json").write_text(
        json.dumps({"thresholds": table,
                    "note": "因果 HI（基线=寿命前 5% 中位数），平滑窗 1；"
                            "first_pct = 首次越过门槛的位置占寿命百分比"},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 预警阈值扫描（因果 HI，6 个 PRONOSTIA 训练轴承）", "",
          "| 门槛(×基线) | 首次触发均值% | 最晚% | 从未触发(个) | 触发后保持率 | 判定 |",
          "|---|---|---|---|---|---|"]
    for r in table:
        md.append(f"| {r['threshold']:.1f} | {r['first_pct_mean']} | {r['first_pct_max']} | "
                  f"{r['n_never_crossed']} | {r['persistence_mean']} | {r['verdict']} |")
    md += ["", "判据：首次触发均值 < 5% 记为无区分力；> 95% 或从不触发记为报得太晚。",
           "保持率 = 越过门槛后仍在该门槛以上的采样比例，1.0 表示不回头。", ""]
    (REPORTS_DIR / "hi_threshold_sweep.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n写出：{REPORTS_DIR / 'hi_threshold_sweep.json'}")
    print(f"写出：{REPORTS_DIR / 'hi_threshold_sweep.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
