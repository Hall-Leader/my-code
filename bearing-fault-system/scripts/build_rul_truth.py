"""推导 PRONOSTIA 测试轴承的 RUL 真值（自洽口径，不依赖文献数字）。

依据：`Full_Test_Set` 里 11 个测试轴承是**跑到失效**的完整轨迹，而 `Test_set` 是官方
在失效前截断的部分轨迹。因此对每个轴承：

    失效时刻 T_fail = 最后一个 acc 文件的时刻戳（可用文件数 × 10 s，含 0 号点）
    RUL(t)          = T_fail − t

产出：
    data/processed/pronostia_rul_truth.json   每个轴承的 T_fail / 采样段数 / 时长
    data/processed/pronostia_rul_timeline.csv 逐采样点的 (bearing, idx, t_s, rul_s, rul_h)

⚠️ 口径声明（写进交付文档时必须带上）：
1. 该真值是本机从 Full_Test_Set 自行推导的，**与 PHM2012 官方公布的 RUL 数字可能不同**
   （官方数字混用了 Validation_Set 的信息，且对个别轴承有修正）。
2. 实际失效时刻由实验室人工判定，数据里不存在"这个文件坏了"的标记；本脚本用
   "最后一个文件"作为失效点定义，是文献里最通行的近似，属于**真值的一阶近似**。
3. 结论：训练只用 `Learning_set`（6 轴承），测试只用 `Test_set` 的输入，
   `Full_Test_Set` **仅用于生成真值**，绝不进训练——否则就是拿答案当输入。

用法：
    .venv/Scripts/python.exe scripts/build_rul_truth.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bfda.config import PROCESSED_DIR, PRONOSTIA_FULL_TEST, PRONOSTIA_TEST  # noqa: E402
from bfda.data.pronostia import iter_runs  # noqa: E402

INTERVAL_S = 10.0   # 每 10 秒一次采集


def main() -> int:
    full = {r.name: r for r in iter_runs(PRONOSTIA_FULL_TEST)}
    trunc = {r.name: r for r in iter_runs(PRONOSTIA_TEST)}
    if not full:
        print(f"!! Full_Test_Set 为空：{PRONOSTIA_FULL_TEST}", file=sys.stderr)
        return 1

    truth: dict[str, dict] = {}
    timeline: list[dict] = []
    print(f"{'轴承':10s} {'工况':>4s} {'截断段数':>8s} {'完整段数':>8s} {'T_fail(h)':>10s} {'截断截止(h)':>11s} {'剩余(h)':>9s}")
    for name in sorted(full):
        run = full[name]
        n_full = run.n_samples
        t_fail_s = n_full * INTERVAL_S
        n_trunc = trunc[name].n_samples if name in trunc else 0
        t_cut_s = n_trunc * INTERVAL_S
        truth[name] = dict(
            condition=run.condition,
            n_full=n_full,
            t_fail_s=t_fail_s,
            t_fail_h=round(t_fail_s / 3600.0, 4),
            n_truncated=n_trunc,
            t_cut_s=t_cut_s,
            rul_at_cut_s=max(t_fail_s - t_cut_s, 0.0),
            rul_at_cut_h=round(max(t_fail_s - t_cut_s, 0.0) / 3600.0, 4),
        )
        for i in range(n_full):
            t = i * INTERVAL_S
            timeline.append(dict(bearing=name, idx=i, t_s=t,
                                 rul_s=max(t_fail_s - t, 0.0),
                                 rul_h=round(max(t_fail_s - t, 0.0) / 3600.0, 4)))
        print(f"{name:10s} {run.condition:>4d} {n_trunc:>8d} {n_full:>8d} "
              f"{t_fail_s/3600:>10.4f} {t_cut_s/3600:>11.4f} {max(t_fail_s-t_cut_s,0)/3600:>9.4f}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    meta = dict(
        source=str(PRONOSTIA_FULL_TEST),
        truncated_source=str(PRONOSTIA_TEST),
        interval_s=INTERVAL_S,
        definition="T_fail = n_full * 10s；RUL(t) = T_fail − t",
        caveat="自洽推导，与 PHM2012 官方 RUL 数字可能不同；Full_Test_Set 不参与训练",
        bearings=truth,
    )
    (PROCESSED_DIR / "pronostia_rul_truth.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    tl = PROCESSED_DIR / "pronostia_rul_timeline.csv"
    with tl.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["bearing", "idx", "t_s", "rul_s", "rul_h"])
        w.writeheader()
        w.writerows(timeline)

    tot = sum(v["n_full"] for v in truth.values())
    print(f"\n写出：{PROCESSED_DIR/'pronostia_rul_truth.json'}")
    print(f"写出：{tl}（{len(timeline)} 行，11 轴承 / 共 {tot} 采样段）")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
