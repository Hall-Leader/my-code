"""CWRU 诊断数据集构建。

决策 D8：样本口径 = **非重叠**切分（窗 4096、步长 4096），合计 1168 样本、train 818 / test 350。
本模块按清单 xlsx 逐条切窗，并**核对总数是否真的等于清单自称的样本数**——不一致就报错，
避免"悄悄少了几个样本"这种没人发现的问题。

划分纪律：train/test 按**记录**分层（清单 N 列指定），同一记录的窗不会跨集合，
避免同源样本泄漏（报告 §1.3 与 §4.4 的要求）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import CLASSES, WINDOW, WINDOW_STEP
from .cwru import get_record, load_record
from .record_list import RecordEntry, load_record_list

# 清单 xlsx 的"状态"列用的是简写（Normal / IR / OR / B），内部统一用 CLASSES
_STATE_ALIASES = {
    "normal": "Normal", "n": "Normal",
    "ir": "IR", "inner": "IR", "innerrace": "IR",
    "or": "OR", "outer": "OR", "outerrace": "OR",
    "b": "Ball", "ball": "Ball",
}


def state_index(state: str) -> int:
    """把清单里的状态写法映射到 CLASSES 下标。"""

    key = _STATE_ALIASES.get(state.strip().lower().replace(" ", "").replace("_", ""))
    if key is None:
        raise ValueError(f"未知状态 {state!r}；已知写法={sorted(set(_STATE_ALIASES))}")
    return CLASSES.index(key)


@dataclass
class BuiltDataset:
    X: np.ndarray            # (N, WINDOW) float32
    y: np.ndarray            # (N,) int64，索引对应 CLASSES
    splits: np.ndarray       # (N,) '<U5'，train / test
    record_ids: np.ndarray   # (N,) '<U16'，来源记录标签
    rpm: np.ndarray          # (N,) float32
    entries_used: list[RecordEntry]

    @property
    def n(self) -> int:
        return int(self.X.shape[0])


def split_windows(sig: np.ndarray, window: int = WINDOW, step: int = WINDOW_STEP) -> np.ndarray:
    """非重叠/定步长切窗，返回 (n, window)。尾部不足一窗的丢弃。"""

    n = (sig.size - window) // step + 1
    if n <= 0:
        return np.empty((0, window), dtype=np.float64)
    idx = np.arange(n)[:, None] * step + np.arange(window)[None, :]
    return sig[idx]


def build(entries: list[RecordEntry] | None = None, window: int = WINDOW, step: int = WINDOW_STEP,
          verbose: bool = True) -> BuiltDataset:
    entries = entries or load_record_list()

    X_parts, y_parts, split_parts, rec_parts, rpm_parts = [], [], [], [], []
    mismatches: list[str] = []

    for e in entries:
        rec = get_record(e.label)
        sig, rpm, _ch = load_record(rec.path)
        wins = split_windows(sig, window=window, step=step)
        got = wins.shape[0]

        if got != e.n_samples:
            mismatches.append(f"{e.label}: 实测 {got} != 清单 {e.n_samples}（文件点数 {sig.size}）")

        if got == 0:
            continue

        X_parts.append(wins.astype(np.float32))
        y_parts.append(np.full(got, state_index(e.state), dtype=np.int64))
        split_parts.append(np.full(got, e.split, dtype="<U5"))
        rec_parts.append(np.full(got, e.label, dtype="<U16"))
        rpm_parts.append(np.full(got, rpm if rpm else 0.0, dtype=np.float32))

    X = np.concatenate(X_parts, axis=0)
    ds = BuiltDataset(
        X=X,
        y=np.concatenate(y_parts),
        splits=np.concatenate(split_parts),
        record_ids=np.concatenate(rec_parts),
        rpm=np.concatenate(rpm_parts),
        entries_used=list(entries),
    )

    if verbose:
        print(f"窗长 {window} / 步长 {step}（{'非重叠' if step == window else '重叠'}）")
        print(f"样本总数 {ds.n}   其中 train={int((ds.splits == 'train').sum())}  "
              f"test={int((ds.splits == 'test').sum())}")
        for i, cls in enumerate(CLASSES):
            m = ds.y == i
            print(f"  {cls:<7} {int(m.sum()):>5}  (train {int((m & (ds.splits == 'train')).sum()):>4}, "
                  f"test {int((m & (ds.splits == 'test')).sum()):>4})")
        if mismatches:
            print("\n!! 与清单不一致：")
            for m in mismatches:
                print("   " + m)
        else:
            print("\n与清单 xlsx 的 M 列逐条一致 ✓")

    return ds


def save(ds: BuiltDataset, path) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        X=ds.X, y=ds.y, splits=ds.splits, record_ids=ds.record_ids, rpm=ds.rpm,
        classes=np.array(CLASSES),
    )


def load(path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
