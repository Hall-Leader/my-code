"""全量 CWRU 数据清点 + 两项关键核实（可复跑，不依赖上会话的临时脚本）。

产出：reports/full_cwru_inventory.csv（161 个文件的格式/通道/点数/转速）

核实 1｜**8 个"12k"小文件是不是 48k 数据 4 倍抽取的副本**
    12k DE 的 Ball/0028 与 Inner Race/0028 里各有 4 个 ~0.97MB 文件，只有单通道
    X0xx_DE_time、120801 点。官方发布时 0.028 英寸只存在于 48k 子集，且
    483903 / 4 ≈ 120976 与 120801 同量级 —— 怀疑它们是 48k 的 X174/X216 系列按
    `[::4]` 抽取得到的。**若成立，把它们当独立样本会与 48k 数据重复计数**。
    判据：抽取后与 4 倍抽取序列逐点相等 / 相关系数≈1。

核实 2｜**12k DE 逐文件的窗口数**
    30 条清单里"4096 点样本数"列合计 1168，而 243938/4096=59 也是"样本数"量级，
    两者口径需要真正对齐。本脚本对全量 12k DE 逐文件算 floor(n/4096)。

用法：
    .venv/Scripts/python.exe scripts/probe_full_cwru.py
"""

from __future__ import annotations

import csv
import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

REPORTS = Path(__file__).resolve().parents[1] / "reports"
WINDOW = 4096

SUBSETS = [
    "12k Drive End Bearing Fault Data",
    "12k Fan End Bearing Fault Data",
    "48k Drive End Bearing Fault Data",
    "Normal Baseline",
]


def resolve_root(explicit: Path | None = None) -> Path:
    """Resolve CWRU root from CLI, environment, or project data locations."""

    env = os.environ.get("BFDA_CWRU_ROOT")
    project_root = Path(__file__).resolve().parents[1]
    if explicit is not None or env:
        candidates = [explicit if explicit is not None else Path(env)]
    else:
        candidates = [project_root / "data" / "raw" / "CRWU", project_root / "CRWU"]
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "未找到 CWRU 数据根目录，请使用 --cwru-root PATH 或设置 BFDA_CWRU_ROOT。"
    )


def header_kind(p: Path) -> str:
    """区分 MATLAB v5 与 v7.3(HDF5)；后者 scipy.io.loadmat 读不了。"""

    with p.open("rb") as fh:
        head = fh.read(128)
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        return "hdf5"
    if b"MATLAB 5.0 MAT-file" in head:
        return "v5"
    return "unknown"


def master_key(keys: list[str]) -> str:
    """`X130_DE_time` -> `X130`；文件名无 X 号时返回空串。"""

    for k in keys:
        if k.endswith("_DE_time"):
            return k[: -len("_DE_time")]
    return ""


def load_first_de(p: Path) -> np.ndarray:
    md = loadmat(p)
    ks = sorted(k for k in md if k.endswith("_DE_time"))
    return np.asarray(md[ks[0]]).ravel().astype(np.float64)


def main(root: Path | None = None) -> int:
    root = resolve_root(root)
    rows: list[dict] = []
    for sub in SUBSETS:
        base = root / sub
        if not base.exists():
            print(f"!! 缺少子集目录：{base}", file=sys.stderr)
            continue
        for p in sorted(base.rglob("*.mat")):
            fmt = header_kind(p)
            keys: list[str] = []
            n_de = n_fe = n_ba = 0
            rpm: float | str = ""
            if fmt == "v5":
                md = loadmat(p, squeeze_me=False)
                keys = [k for k in md if not k.startswith("__")]
                n_de = sum(int(np.asarray(md[k]).size) for k in keys if k.endswith("_DE_time"))
                n_fe = sum(int(np.asarray(md[k]).size) for k in keys if k.endswith("_FE_time"))
                n_ba = sum(int(np.asarray(md[k]).size) for k in keys if k.endswith("_BA_time"))
                rk = [k for k in keys if k.upper().endswith("RPM")]
                rpm = float(np.asarray(md[rk[0]]).ravel()[0]) if rk else ""
            rows.append(
                dict(
                    subset=sub,
                    rel=p.relative_to(base).as_posix(),
                    record=p.stem,
                    master=master_key(keys),
                    fmt=fmt,
                    size_mb=round(p.stat().st_size / 1e6, 3),
                    n_de=n_de,
                    n_fe=n_fe,
                    n_ba=n_ba,
                    n_de_keys=sum(1 for k in keys if k.endswith("_DE_time")),
                    windows_de=n_de // WINDOW,
                    rpm=rpm,
                    keys=";".join(keys),
                )
            )

    if not rows:
        raise FileNotFoundError(f"{root}: 未找到 MATLAB .mat 数据文件")
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "full_cwru_inventory.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"清单已写：{out}  （{len(rows)} 个文件）")
    print("格式分布：", dict(Counter(r["fmt"] for r in rows)))

    de12 = [r for r in rows if r["subset"] == "12k Drive End Bearing Fault Data"]
    print(f"\n[12k DE] 文件 {len(de12)} 个，窗口合计 {sum(r['windows_de'] for r in de12)}")
    by_kind_size: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in de12:
        parts = r["rel"].split("/")
        by_kind_size[(parts[0], parts[1])].append(r["record"])
    for (kind, size), recs in sorted(by_kind_size.items()):
        loads = sorted({int(x[-1]) for x in recs})
        print(f"  {kind:12s} {size:5s}: {len(recs):2d} 条  loads={loads}  {', '.join(recs)}")

    # ---- 核实 1 ----
    print("\n[核实 1] 12k 目录下的 0.028 小文件 是否 = 48k 数据 [::4] 抽取")
    small = [r for r in de12 if 120000 < r["n_de"] < 121500]
    big48 = [r for r in rows if r["subset"] == "48k Drive End Bearing Fault Data"
             and r["n_de"] > 400000]
    for r in small:
        sig = load_first_de(root / "12k Drive End Bearing Fault Data" / r["rel"])
        best: tuple[float, str, float] | None = None
        for r48 in big48:
            try:
                s48 = load_first_de(root / "48k Drive End Bearing Fault Data" / r48["rel"])
            except Exception:
                continue
            cand = s48[: sig.size * 4 : 4]
            if cand.size != sig.size:
                continue
            d = float(np.max(np.abs(cand - sig)))
            if best is None or d < best[0]:
                best = (d, r48["rel"], float(np.corrcoef(cand, sig)[0, 1]))
        if best:
            print(f"  {r['rel']:34s} n={r['n_de']:7d} -> {best[1]:38s} "
                  f"max|diff|={best[0]:.3e} corr={best[2]:.6f}")
        else:
            print(f"  {r['rel']:34s} n={r['n_de']:7d} -> 无候选")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Inventory CWRU MATLAB files")
    parser.add_argument("--cwru-root", type=Path, help="CWRU 数据根目录")
    raise SystemExit(main(parser.parse_args().cwru_root))
