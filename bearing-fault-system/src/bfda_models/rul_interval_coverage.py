"""检查已生成的 RUL 留出轴承校准结果。"""

from __future__ import annotations

import json

from bfda.config import REPORTS_DIR


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    source = REPORTS_DIR / "rul_interval_calibration.json"
    if not source.exists():
        raise FileNotFoundError(f"缺少校准报告 {source}，请先运行 rul_interval_calibration")
    result = json.loads(source.read_text(encoding="utf-8"))
    validation = result.get("validation")
    if not validation:
        raise RuntimeError("校准报告没有独立验证结果；不能生成覆盖率报告")
    print("=== RUL 留出轴承覆盖率 ===")
    print(f"来源：{result.get('source')}；目标覆盖率：{result.get('target_coverage'):.0%}")
    for segment in validation.get("segments", []):
        print(f"  {segment['segment']}: n={segment['n']}，覆盖率={segment['coverage']:.3f}")
    out = {"nominal": result.get("target_coverage"), "segments": validation["segments"],
           "bounds_h": result.get("segments"), "source": result.get("source"),
           "status": result.get("status"), "verdict": result.get("limitation")}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / "rul_interval_coverage.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
