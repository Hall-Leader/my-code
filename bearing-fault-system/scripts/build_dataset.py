"""构建 CWRU 诊断数据集并落盘。

用法：
    .venv/Scripts/python.exe scripts/build_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import PROCESSED_DIR  # noqa: E402
from bfda.data import dataset  # noqa: E402
from bfda.data.record_list import load_record_list, summarize  # noqa: E402


def main() -> int:
    entries = load_record_list()
    print("清单：" + summarize(entries))
    print()

    ds = dataset.build(entries)

    out = PROCESSED_DIR / "cwru_1168.npz"
    dataset.save(ds, out)
    size_mb = out.stat().st_size / 1048576
    print(f"\n已保存 {out}  ({size_mb:.1f} MB)")

    # 报告 §1.3 自称 1168 / 818 / 350，这里做独立核对
    expect = (1168, 818, 350)
    actual = (ds.n, int((ds.splits == "train").sum()), int((ds.splits == "test").sum()))
    ok = actual == expect
    print(f"报告口径核对：报告 {expect} vs 实测 {actual} -> {'一致 ✓' if ok else '不一致 ✗'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
