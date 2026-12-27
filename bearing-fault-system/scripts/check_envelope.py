"""复现报告 §1.3 / 表2 的包络谱特征频率验证（独立复核，不采信报告数字）。

对 4 条 0 HP、0.007 英寸记录做 Hilbert 包络谱，主峰与 6205-2RS 理论特征频率比对：

    normal_0    -> fr    (报告 29.9 Hz)
    IR007_0     -> BPFI  (报告 161.7 Hz，理论 162.2)
    OR007@6_0   -> BPFO  (报告 107.6 Hz，理论 107.3)
    B007_0      -> BSF   (报告 71.9 Hz，理论 70.5)

用法：
    .venv/Scripts/python.exe scripts/check_envelope.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

# Windows 控制台默认 GBK，中文/符号会 UnicodeEncodeError；强制 UTF-8 输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bfda.config import FS_12K, REPORTS_DIR  # noqa: E402
from bfda.data.cwru import get_record, load_record  # noqa: E402
from bfda.signal.envelope import envelope_spectrum, rms, top_peaks  # noqa: E402
from bfda.signal.fault_freq import REPORT_TABLE2, characteristic_frequencies  # noqa: E402

# 缺 RPM 时的兜底转速（CWRU 官方典型值，与清单 xlsx 一致）
FALLBACK_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}
BAND = (0.0, 2000.0)
TOL_HZ = 3.0


def main() -> int:
    rows = []
    print(f"{'记录':<11} {'通道键':<16} {'点数':>8} {'RPM':>5} {'RMS(g)':>8} "
          f"{'主峰Hz':>8} {'理论Hz':>8} {'ΔHz':>6} {'对象':<5} 判定")
    print("-" * 108)

    for label, (target_key, reported) in REPORT_TABLE2.items():
        rec = get_record(label)
        sig, rpm, ch_key = load_record(rec.path, channel="DE")
        rpm_used = rpm if rpm else FALLBACK_RPM[rec.load_hp]
        rpm_from = "实测" if rpm else "兜底"

        freqs, amps = envelope_spectrum(sig, FS_12K, band=BAND)
        peaks = top_peaks(freqs, amps, fmin=10.0, fmax=500.0, n=5)
        main_f, main_a = peaks[0]

        theo_all = characteristic_frequencies(rpm_used)
        theo = theo_all[target_key]
        delta = main_f - theo
        ok = abs(delta) <= TOL_HZ

        print(f"{label:<11} {ch_key:<16} {sig.size:>8} {rpm_used:>5.0f} {rms(sig):>8.4f} "
              f"{main_f:>8.1f} {theo:>8.1f} {delta:>+6.1f} {target_key:<5} "
              f"{'✓ 命中' if ok else '✗ 偏离'}  (报告 {reported} Hz)")

        top_str = ", ".join(f"{f:.1f}" for f, _ in peaks)
        print(f"{'':<11} Top5 峰: {top_str}")
        print(f"{'':<11} 其它理论频率: fr={theo_all['fr']:.1f} BPFI={theo_all['BPFI']:.1f} "
              f"BPFO={theo_all['BPFO']:.1f} BSF={theo_all['BSF']:.1f} FTF={theo_all['FTF']:.1f}  "
              f"(RPM 来源: {rpm_from})")

        rows.append({
            "label": label,
            "state": rec.state,
            "channel_key": ch_key,
            "n_points": sig.size,
            "rpm": rpm_used,
            "rpm_source": rpm_from,
            "rms_g": round(rms(sig), 4),
            "main_peak_hz": round(main_f, 2),
            "theory_hz": round(theo, 2),
            "delta_hz": round(delta, 2),
            "target": target_key,
            "reported_hz": reported,
            "hit": ok,
            "top5_peaks_hz": [round(f, 2) for f, _ in peaks],
        })

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "cwru_envelope_check.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n_hit = sum(r["hit"] for r in rows)
    print("-" * 108)
    print(f"命中 {n_hit}/{len(rows)}；结果已写入 {out}")
    return 0 if n_hit == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
