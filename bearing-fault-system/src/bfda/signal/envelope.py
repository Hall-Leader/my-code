"""包络谱分析（Hilbert 解调）。

报告 §3.2 的主选机理路线：带通滤波（关注 0~2 kHz）→ Hilbert 求包络 → FFT。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, hilbert


def bandpass(x: np.ndarray, fs: float, low: float | None = None, high: float | None = None, order: int = 4) -> np.ndarray:
    """零相位带通/低通/高通（filtfilt，避免相位失真）。"""

    nyq = fs / 2.0

    def _wn(f: float) -> float:
        # 触到 Nyquist（如 fs=12k 时取 high=6000）会让 butter 报
        # "critical frequencies must be 0 < Wn < 1"，这里 clamp 到 0.999
        return min(max(f / nyq, 1e-6), 0.999)

    if low and high:
        wn = [_wn(low), _wn(high)]
        btype = "band"
    elif low:
        wn = _wn(low)
        btype = "high"
    elif high:
        wn = _wn(high)
        btype = "low"
    else:
        return x.copy()
    b, a = butter(order, wn, btype=btype)
    # ★ filtfilt 要求 x.size > padlen（四阶滤波器 padlen=15）。
    #   实测：10 点的 `.mat` 能被 read_mat 正常接受，但图表页取包络谱时
    #   就抛 scipy 内部的 "length of the input vector x must be greater than
    #   padlen, which is 15"，而 plot_signals / plot_compare 都没 try/except。
    _padlen = 3 * (2 * order + 1) - 1          # 与 scipy 对 default padlen 的定义一致
    if x.size <= _padlen:
        raise ValueError(
            f"信号只有 {x.size} 点，不足以做带通滤波（需 > {_padlen} 点）")
    return filtfilt(b, a, x)


def envelope(x: np.ndarray, fs: float, band: tuple[float, float] = (0.0, 2000.0), detrend: bool = True) -> np.ndarray:
    """返回解析信号的包络（已去均值）。"""

    if np.asarray(x).size < 16:
        raise ValueError(f"信号只有 {np.asarray(x).size} 点，不足以做包络分析（至少需 16 点）")
    y = x - np.mean(x) if detrend else x
    low, high = band
    y = bandpass(y, fs, low if low > 0 else None, high if high > 0 else None)
    env = np.abs(hilbert(y))
    return env - np.mean(env)


def envelope_spectrum(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float] = (0.0, 2000.0),
    detrend: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """包络谱。

    Returns
    -------
    freqs : (M,) 单边频率轴
    amps : (M,) 幅值（归一化到长度，便于跨记录比较）
    """

    env = envelope(x, fs, band=band, detrend=detrend)
    n = env.size
    spec = np.fft.rfft(env)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = np.abs(spec) / n
    return freqs, amps


def top_peaks(
    freqs: np.ndarray,
    amps: np.ndarray,
    fmin: float = 10.0,
    fmax: float = 500.0,
    n: int = 5,
) -> list[tuple[float, float]]:
    """返回 (fmin, fmax) 区间内幅值最高的 n 个峰 (频率, 幅值)，按幅值降序。"""

    mask = (freqs >= fmin) & (freqs <= fmax)
    f = freqs[mask]
    a = amps[mask]
    if f.size == 0:
        return []
    # 局部极大值优先；退化时直接取全局最大
    idx_local = np.where((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]))[0] + 1
    idx = idx_local if idx_local.size else np.array([int(np.argmax(a))])
    order = idx[np.argsort(a[idx])[::-1][:n]]
    return [(float(f[i]), float(a[i])) for i in order]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))
