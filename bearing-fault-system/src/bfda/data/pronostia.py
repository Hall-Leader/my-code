"""PRONOSTIA / FEMTO 轴承退化数据集读取。

数据形态（实测）：
    <set>/<BearingX_Y>/acc_XXXXX.csv    每文件 2560 点 × 2 通道，每 10 秒采一次 0.1 秒
    <set>/<BearingX_Y>/temp_XXXXX.csv   温度记录，部分轴承没有

行格式：`时,分,秒,微秒,水平加速度(g),垂直加速度(g)`

★ 坑：**分隔符不统一**。实测 `Learning_set/Bearing1_1` 用逗号
  （`9,39,39,65664,0.552,-0.146`），而 `Full_Test_set/Bearing1_3` 用分号
  （`8;8;0;4.2504e+05;0.065;-0.058`）。写死任何一种都会在另一个子集上炸，
  所以按首行**检测**分隔符。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

FS = 25_600
SAMPLE_LEN = 2560          # 每次采集 0.1 s
INTERVAL_S = 10.0          # 每 10 秒采一次
_CANDIDATE_DELIMS = (",", ";", "\t")


def detect_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        head = fh.readline()
    counts = {d: head.count(d) for d in _CANDIDATE_DELIMS}
    best = max(counts, key=lambda d: counts[d])
    if counts[best] == 0:
        raise ValueError(f"{path.name}: 无法识别分隔符，首行={head[:80]!r}")
    return best


def read_acc(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """读一个 acc 文件，返回 (水平加速度, 垂直加速度, 起始时刻[秒])。"""

    arr = np.loadtxt(path, delimiter=detect_delimiter(path), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 6:
        raise ValueError(f"{path.name}: 期望 6 列，实得 {arr.shape[1]} 列")
    t = float(arr[0, 0] * 3600 + arr[0, 1] * 60 + arr[0, 2] + arr[0, 3] / 1e6)
    return arr[:, 4], arr[:, 5], t


def read_temp(path: Path) -> tuple[float, float] | None:
    """读温度文件，返回 (时刻[秒], 温度)；文件异常时返回 None。"""

    try:
        arr = np.loadtxt(path, delimiter=detect_delimiter(path), dtype=np.float64)
    except Exception:
        return None
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] < 5:
        return None
    t = float(arr[0, 0] * 3600 + arr[0, 1] * 60 + arr[0, 2] + arr[0, 3] / 1e6)
    return t, float(arr[0, 4])


@dataclass(frozen=True)
class BearingRun:
    """一个轴承的一次全寿命（或截断）记录。"""

    name: str            # Bearing1_1
    condition: int       # 工况号 1/2/3
    index: int           # 该工况下的轴承序号
    directory: Path
    acc_files: tuple[Path, ...]
    temp_files: tuple[Path, ...]

    @property
    def n_samples(self) -> int:
        return len(self.acc_files)

    @property
    def duration_s(self) -> float:
        return self.n_samples * INTERVAL_S


def load_run(directory: Path) -> BearingRun:
    parts = directory.name.split("_")
    cond = int(parts[0].replace("Bearing", ""))
    idx = int(parts[1])
    return BearingRun(
        name=directory.name,
        condition=cond,
        index=idx,
        directory=directory,
        acc_files=tuple(sorted(directory.glob("acc_*.csv"))),
        temp_files=tuple(sorted(directory.glob("temp_*.csv"))),
    )


def iter_runs(root: Path) -> Iterator[BearingRun]:
    if not root.exists():
        return
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        run = load_run(d)
        if run.acc_files:
            yield run


def load_acc_times(run: BearingRun, max_files: int | None = None) -> np.ndarray:
    """返回每个 acc 文件的**起始时刻**（秒），与 `load_signal_series` 的行一一对应。

    为什么需要它：温度文件与加速度文件的**采样密度不同**（实测 466 vs 2803），
    必须按时间对齐，不能按下标。原来的代码用下标对齐，等于把整段温度序列
    硬塞给前 16.6% 的加速度采样 —— 温度特征基本是错的（见决策记录 §J28）。
    """

    files = run.acc_files[:max_files] if max_files else run.acc_files
    out = np.empty(len(files), dtype=np.float64)
    for i, f in enumerate(files):
        try:
            _h, _v, t = read_acc(f)
            out[i] = t
        except Exception:                                      # noqa: BLE001
            out[i] = np.nan
    return out


def load_signal_series(run: BearingRun, max_files: int | None = None) -> np.ndarray:
    """把整条寿命的 acc 文件堆成一个 (n_samples, 2560, 2) 数组。"""

    files = run.acc_files[:max_files] if max_files else run.acc_files
    # ★ 用 `np.zeros` 而不是 `np.empty`：`np.empty` 只写前 n 点时，
    #   尾部会是**未初始化内存**（实测会得到 1e-33 这类垃圾值），
    #   被当成真实样本静默污染特征。实际数据都是 2560 点，
    #   但任何被截断的文件都会触发。
    out = np.zeros((len(files), SAMPLE_LEN, 2), dtype=np.float32)
    for i, f in enumerate(files):
        h, v, _t = read_acc(f)
        if h.size != SAMPLE_LEN or v.size != SAMPLE_LEN:
            raise ValueError(
                f"{f.name}: sample length mismatch; expected {SAMPLE_LEN} points, "
                f"got horizontal={h.size}, vertical={v.size}"
            )
        out[i, :, 0] = h
        out[i, :, 1] = v
    return out
