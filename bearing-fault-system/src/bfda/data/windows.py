"""按清单流式读取 CWRU 窗口（训练/推理共用同一套切窗口径）。

设计取舍：
- **不落大 npz**：1922 窗 × 4096 点 × float32 ≈ 31 MB，且切窗口径一改就得重建，
  容易和代码脱节。这里每次按 `dataset_manifest.json` 现读现切，口径永远与清单一致。
- **归一化统计量必须来自训练集**：`WindowSet.zscore_stats()` 只吃 manifest 里的 train 记录。
  测试集/推理期复用同一套 mean/std —— 这是 §D13 那条纪律的代码化，不能靠自觉。
- **标签与来源一起带出来**：每个窗口都记得自己属于哪条记录、哪个载荷、哪个尺寸，
  按记录分组的 CV 与错误归因（§C3 那种"某条记录全错"）都靠这个。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ..config import CLASSES, PROCESSED_DIR, WINDOW, WINDOW_STEP
from .inventory import expected_de_key

SIZE_CLASSES: tuple[float, ...] = (0.007, 0.014, 0.021, 0.028)
"""严重度分类的类别（英寸）。Normal 记录没有尺寸，用 size_index = -1 表示。"""

MANIFEST_PATH = PROCESSED_DIR / "dataset_manifest.json"


@dataclass(frozen=True)
class WindowSet:
    """一批窗口 + 它们的标签与来源。"""

    x: np.ndarray                 # (n, 1, WINDOW) float32
    y_state: np.ndarray           # (n,) int64，CLASSES 下标
    y_size: np.ndarray            # (n,) int64，SIZE_CLASSES 下标；Normal 为 -1
    y_load: np.ndarray            # (n,) int64，0~3 HP
    record_id: np.ndarray         # (n,) int64，指向 self.records
    records: tuple[dict, ...]     # 每条记录一行元数据
    window_index: np.ndarray      # (n,) int64，窗口在该记录内的序号

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_records(self) -> int:
        return len(self.records)

    def group_ids(self) -> np.ndarray:
        """按记录分组的组号（用于 StratifiedGroupKFold / 错误归因）。"""

        return self.record_id

    def zscore_stats(self) -> tuple[float, float]:
        """全局 mean/std（**只应在训练集上调用**）。"""

        m = float(self.x.mean())
        s = float(self.x.std())
        return m, s

    def normalized(self, mean: float, std: float) -> np.ndarray:
        """用给定的 mean/std 归一化并返回新数组（不改自身）。"""

        return ((self.x - mean) / (std if std > 1e-12 else 1.0)).astype(np.float32)

    def describe(self) -> str:
        from collections import Counter

        st = Counter(CLASSES[i] for i in self.y_state)
        sz = Counter("—" if i < 0 else f"{SIZE_CLASSES[i]:.3f}" for i in self.y_size)
        return (f"{self.n_records} 条记录 / {len(self)} 窗口 | 状态 {dict(st)} | 尺寸 {dict(sz)}")


def load_manifest(path: Path | None = None) -> dict:
    p = path or MANIFEST_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"缺少数据集清单 {p}；先运行：PYTHONPATH=src python -m bfda.data.build_manifest"
        )
    return json.loads(p.read_text(encoding="utf-8"))


def read_record_signal(rec: dict) -> np.ndarray:
    """读一条记录的 DE 通道（按清单的 n_de 截断，与窗口账对齐）。"""

    mat = loadmat(rec["path"])
    key = expected_de_key(mat)
    x = np.asarray(mat[key]).ravel().astype(np.float32)
    n = int(rec["n_de"])
    return x[:n] if n and x.size >= n else x


def cut_windows(x: np.ndarray, window: int = WINDOW, step: int = WINDOW_STEP) -> np.ndarray:
    """非重叠（或按 step）切窗，返回 (n, 1, window)。不足一窗的尾巴丢弃。"""

    n = (x.size - window) // step + 1
    if n <= 0:
        return np.empty((0, 1, window), dtype=np.float32)
    idx = np.arange(n)[:, None] * step + np.arange(window)[None, :]
    return x[idx].astype(np.float32)[:, None, :]


def _size_index(size_inch: float | None) -> int:
    if size_inch is None:
        return -1
    return SIZE_CLASSES.index(round(float(size_inch), 3))


def build_window_set(manifest: dict, split: str) -> WindowSet:
    """按 split（"train" / "test"）把所有窗口读进来。"""

    recs = [r for r in manifest["records"] if r["split"] == split]
    if not recs:
        raise ValueError(f"清单里没有 split={split!r} 的记录")

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    yz: list[np.ndarray] = []
    yl: list[np.ndarray] = []
    rid: list[np.ndarray] = []
    widx: list[np.ndarray] = []
    meta: list[dict] = []

    window = int(manifest["window"])
    step = int(manifest["window_step"])

    for i, rec in enumerate(sorted(recs, key=lambda r: r["rel"])):
        sig = read_record_signal(rec)
        w = cut_windows(sig, window, step)
        if w.shape[0] != rec["windows"]:
            raise ValueError(
                f"{rec['rel']}: 实际切出 {w.shape[0]} 窗，清单记 {rec['windows']} 窗 —— "
                "清单与切窗口径不一致，拒绝继续（避免悄悄少几个样本）"
            )
        xs.append(w)
        n = w.shape[0]
        ys.append(np.full(n, CLASSES.index(rec["state"]), dtype=np.int64))
        yz.append(np.full(n, _size_index(rec["size_inch"]), dtype=np.int64))
        yl.append(np.full(n, int(rec["load_hp"]), dtype=np.int64))
        rid.append(np.full(n, i, dtype=np.int64))
        widx.append(np.arange(n, dtype=np.int64))
        meta.append(rec)

    return WindowSet(
        x=np.concatenate(xs).astype(np.float32),
        y_state=np.concatenate(ys),
        y_size=np.concatenate(yz),
        y_load=np.concatenate(yl),
        record_id=np.concatenate(rid),
        records=tuple(meta),
        window_index=np.concatenate(widx),
    )


def subset(ws: WindowSet, mask: np.ndarray) -> WindowSet:
    """按**窗口级**掩码取子集，同时丢弃不再出现的记录并重编号。

    ⚠️ `mask` 必须与 `len(ws)` 等长（一个窗口一个布尔值）。
    如果你想按"记录"筛选，用 `windows_for_records()` 先展开成窗口级掩码 ——
    直接把手写的记录级掩码传进来会**静默截断数据集**
    （`np.flatnonzero([True,True,...])` 会被当成窗口下标 0,1,2...），
    这是本项目踩过的坑之一（见 H6 记录）。
    """

    mask = np.asarray(mask)
    if mask.shape != (len(ws),):
        raise ValueError(
            f"掩码形状 {mask.shape} 与窗口数 {len(ws)} 不符；"
            "记录级掩码请先用 windows_for_records() 展开"
        )
    keep = np.flatnonzero(mask)
    used = np.unique(ws.record_id[keep])
    remap = {int(old): i for i, old in enumerate(used)}
    return WindowSet(
        x=ws.x[keep],
        y_state=ws.y_state[keep],
        y_size=ws.y_size[keep],
        y_load=ws.y_load[keep],
        record_id=np.array([remap[int(v)] for v in ws.record_id[keep]], dtype=np.int64),
        records=tuple(ws.records[int(i)] for i in used),
        window_index=ws.window_index[keep],
    )


def windows_for_records(ws: WindowSet, keep_records: np.ndarray) -> np.ndarray:
    """把**记录级**布尔掩码（长度 = n_records）展开成**窗口级**掩码（长度 = len(ws)）。"""

    keep_records = np.asarray(keep_records, dtype=bool)
    if keep_records.shape != (ws.n_records,):
        raise ValueError(
            f"记录级掩码长度 {keep_records.shape} 与记录数 {ws.n_records} 不符"
        )
    return keep_records[ws.record_id]


def subset_by_records(ws: WindowSet, keep_records: np.ndarray) -> WindowSet:
    """按记录筛选的便捷入口：内部先展开成窗口级掩码，避免上面那个静默截断坑。"""

    out = subset(ws, windows_for_records(ws, keep_records))
    expected = int(np.asarray(keep_records, dtype=bool).sum())
    if out.n_records != expected:
        raise AssertionError(f"按记录筛选后得到 {out.n_records} 条，期望 {expected} 条")
    return out


def main() -> int:
    """自检：把 train/test 都读一遍，打印规模与标签分布。"""

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    man = load_manifest()
    tr = build_window_set(man, "train")
    te = build_window_set(man, "test")
    print("train:", tr.describe())
    print("test :", te.describe())
    mean, std = tr.zscore_stats()
    print(f"训练集统计量：mean={mean:.6f} std={std:.6f}（推理期必须复用这一组）")
    print(f"归一化后 train 均值={tr.normalized(mean, std).mean():.3e} "
          f"标准差={tr.normalized(mean, std).std():.6f}")
    print(f"窗口张量形状：train {tr.x.shape}，test {te.x.shape}，dtype={tr.x.dtype}")
    print(f"按记录分组数：train {tr.n_records}，test {te.n_records}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
