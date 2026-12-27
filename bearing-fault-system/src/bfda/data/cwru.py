"""CWRU 轴承数据集读取。

要点（踩过的坑）：
1. 12k 驱动端、12k 风扇端、48k 驱动端三个子集里**有同名文件**（都有 `B007_0.mat`），
   必须严格限定在 `12k Drive End Bearing Fault Data` 与 `Normal Baseline` 目录内匹配。
2. `.mat` 内部变量名不统一：官方原始文件用 `X097_DE_time`，部分重命名版本用 `DE_time`。
   本模块按优先级自动挑选驱动端通道，并把选中的键名回报出来，避免"静默读错通道"。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.io import loadmat

from ..config import CWRU_12K_DE, CWRU_NORMAL

_META_KEYS = {"__header__", "__version__", "__globals__"}

_FAULT_RE = re.compile(r"^(?P<kind>IR|OR|B)(?P<size>\d{3})(?:@(?P<pos>\d+))?_(?P<load>\d)$")
_NORMAL_RE = re.compile(r"^normal_(?P<load>\d)$")


@dataclass(frozen=True)
class CwruRecord:
    """一条 CWRU 记录。"""

    label: str            # 记录标签，如 IR007_0
    path: Path
    state: str            # Normal / IR / OR / Ball
    fault_size: float     # 英寸；正常为 0.0
    load_hp: int          # 载荷 HP
    outer_position: int | None = None   # 外圈故障位置（6/3/12），仅 OR 有

    @property
    def is_normal(self) -> bool:
        return self.state == "Normal"


def _pick_channel_keys(mat: dict, hint: str) -> list[str]:
    """返回匹配 hint（如 DE）的候选键，按优先级排序。"""

    keys = [k for k in mat if k not in _META_KEYS]
    scored: list[tuple[int, str]] = []
    for k in keys:
        u = k.upper()
        if f"{hint}_TIME" in u:          # X097_DE_time / DE_time
            scored.append((0, k))
        elif u.endswith(f"_{hint}") or u == hint:
            scored.append((1, k))
        elif hint == "DE" and "DRIVE" in u:
            scored.append((2, k))
    scored.sort()
    return [k for _, k in scored]


def _pick_rpm_key(mat: dict) -> str | None:
    for k in mat:
        if k in _META_KEYS:
            continue
        if "RPM" in k.upper():
            return k
    return None


@lru_cache(maxsize=64)
def _load_mat_cached(path_str: str) -> dict:
    return loadmat(path_str)


def load_record(path: Path, channel: str = "DE") -> tuple[np.ndarray, float | None, str]:
    """读取一条记录。

    Returns
    -------
    signal : (N,) float64，指定通道的振动信号
    rpm : 实测转速；缺失时为 None
    channel_key : 实际用到的变量名（回报出来，便于核对没读错通道）
    """

    mat = _load_mat_cached(str(path))
    keys = _pick_channel_keys(mat, channel)
    if not keys:
        raise KeyError(f"{path.name}: 找不到 {channel} 通道，现有键={list(mat)}")
    key = keys[0]
    sig = np.asarray(mat[key], dtype=np.float64).ravel()

    rpm_key = _pick_rpm_key(mat)
    rpm = float(np.asarray(mat[rpm_key]).ravel()[0]) if rpm_key else None
    return sig, rpm, key


def parse_label(label: str) -> tuple[str, float, int, int | None] | None:
    """把记录标签解析成 (state, fault_size_inch, load_hp, outer_position)。"""

    m = _NORMAL_RE.match(label)
    if m:
        return "Normal", 0.0, int(m.group("load")), None

    m = _FAULT_RE.match(label)
    if not m:
        return None
    kind = m.group("kind")
    size = int(m.group("size")) / 1000.0      # 007 -> 0.007
    load = int(m.group("load"))
    pos = int(m.group("pos")) if m.group("pos") else None
    # OR 位置标记：@6 = Centered，@3 = Orthogonal，@12 = Opposite
    return kind, size, load, pos


def _search_roots() -> list[Path]:
    return [CWRU_12K_DE, CWRU_NORMAL]


@lru_cache(maxsize=1)
def index_records() -> dict[str, CwruRecord]:
    """建立 记录标签 -> CwruRecord 的索引（仅 12k 驱动端 + Normal Baseline）。"""

    by_stem: dict[str, Path] = {}
    for root in _search_roots():
        if not root.exists():
            continue
        for p in root.rglob("*.mat"):
            # 同名冲突时保留第一个（12k 驱动端优先于 Normal，二者无交集）
            by_stem.setdefault(p.stem, p)

    out: dict[str, CwruRecord] = {}
    for stem, path in by_stem.items():
        parsed = parse_label(stem)
        if parsed is None:
            continue  # 144.mat / 246.mat 之类，不在 30 条清单内
        state, size, load, pos = parsed
        out[stem] = CwruRecord(
            label=stem,
            path=path,
            state=state,
            fault_size=size,
            load_hp=load,
            outer_position=pos,
        )
    return out


def iter_records() -> Iterator[CwruRecord]:
    yield from index_records().values()


def get_record(label: str) -> CwruRecord:
    idx = index_records()
    if label not in idx:
        raise KeyError(f"找不到记录 {label}；可用示例={sorted(idx)[:8]}...")
    return idx[label]


def record_note(label: str) -> str:
    """给出一条记录的定位说明（用于日志/截图，避免"读错子集"）。"""

    rec = get_record(label)
    try:
        rel = rec.path.relative_to(rec.path.parents[2])
    except IndexError:
        rel = rec.path.name
    return f"{label} [{rec.state} {rec.fault_size:.3f}in {rec.load_hp}HP] -> {rel}"
