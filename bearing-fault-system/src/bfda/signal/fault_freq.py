"""轴承故障特征频率（机理侧）。

6205-2RS 几何：节径 D=39.04 mm，滚动体直径 d=7.94 mm，球数 n=9，接触角 α=0。

    fr   = rpm / 60
    BPFI = (n/2) * (1 + (d/D)cosα) * fr
    BPFO = (n/2) * (1 - (d/D)cosα) * fr
    BSF  = (D/(2d)) * (1 - ((d/D)cosα)^2) * fr
    FTF  = (1/2) * (1 - (d/D)cosα) * fr
"""

from __future__ import annotations

import math

from ..config import BEARING


def characteristic_frequencies(rpm: float, bearing: dict | None = None) -> dict[str, float]:
    b = bearing or BEARING
    fr = rpm / 60.0
    n = b["n_balls"]
    d = b["ball_dia_mm"]
    D = b["pitch_dia_mm"]
    ca = math.cos(math.radians(b["contact_angle_deg"]))
    ratio = (d / D) * ca

    return {
        "fr": fr,
        "BPFI": 0.5 * n * (1 + ratio) * fr,
        "BPFO": 0.5 * n * (1 - ratio) * fr,
        "BSF": (D / (2 * d)) * (1 - ratio**2) * fr,
        "FTF": 0.5 * (1 - ratio) * fr,
    }


# 报告 §1.3 表2 用来比对的四个工况（0 HP、0.007 英寸）
REPORT_TABLE2 = {
    "normal_0": ("fr", 29.9),
    "IR007_0": ("BPFI", 162.2),
    "OR007@6_0": ("BPFO", 107.3),
    "B007_0": ("BSF", 70.5),
}
