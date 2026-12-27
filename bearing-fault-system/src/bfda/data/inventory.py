"""CWRU 12k 驱动端数据集的**清单生成与三维分层划分**（决策 D15）。

为什么不继续用桌面那份 `CRWU_精选30条记录清单.xlsx`：
1. 它只覆盖 30 条记录，而 12k DE 子集实际有 60 个文件（§F1）；
2. 它是人手维护的，标签、尺寸、载荷、样本数列都要人工对齐，错一处没人发现；
3. 目录结构本身已经把标签编码进去了 —— 让代码去读，比让人去抄可靠。

**载荷不靠命名猜**：CWRU 的 `.mat` 里有真转速字段（如 `X144RPM = 1797`），
本模块优先从 RPM 反推载荷档（实测四档转速带清晰可分：~1796 / ~1772 / ~1749 / ~1723），
只在 RPM 字段缺失时才回退到显式登记表 —— 且那种情况会在体检里点名。

目录结构（实测）：

    12k Drive End Bearing Fault Data/
        Ball/0007/B007_0.mat                      4 尺寸 × 4 载荷 = 16 文件
        Inner Race/0021/IR021_3.mat               16 文件
        Outer Race/Centered/0007/OR007@6_0.mat    @6：3 尺寸 × 4 = 12 文件
        Outer Race/Opposite/0007/OR007@12_1.mat   @12：2 尺寸 × 4 = 8 文件
        Outer Race/Orthogonal/0007/144.mat        @3：2 尺寸 × 4 = 8 文件（文件名是纯数字！）
    Normal Baseline/normal_0.mat                  4 文件（载荷 = 文件名末位）

合计 60 文件 / 1741 窗口（故障） + 4 文件 / 531 窗口（正常）。

⚠️ **正常基线的 `normal_1.mat` 与 `normal_2.mat` 内部含多段记录**（实测 `normal_1` 里
同时有 `X097_DE_time` 与 `X098_DE_time`），所以逐文件窗口数必须取**最后一段**才是
"该文件代表的那条记录"；照单全加会把同一条记录数两遍。本模块的 `expected_de_key()`
处理这件事，窗口账在 `scripts/report_dataset_plan.py` 里对齐。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.io import loadmat

from ..config import CWRU_12K_DE, CWRU_NORMAL

# 外圈缺陷位置：目录名 -> 报告用的位置代号
_OR_POSITION = {"Centered": "@6", "Orthogonal": "@3", "Opposite": "@12"}

_FAULT_RE = re.compile(r"^(?P<kind>B|IR|OR)(?P<size>\d{3})(?:@(?P<pos>\d+))?_(?P<load>\d)$")
_NORMAL_RE = re.compile(r"^normal_(?P<load>\d)$")
_NUMERIC_RE = re.compile(r"^(?P<num>\d{1,4})$")

# RPM -> 载荷档。四条实测转速带：1796~1798 / 1771~1774 / 1747~1752 / 1719~1728（rpm）。
# 用带中点分界，留足余量；未落入任何带的记录会被判为 None 并在体检里报出。
_LOAD_BANDS: tuple[tuple[float, float, int], ...] = (
    (1784.0, 1810.0, 0),
    (1759.0, 1784.0, 1),
    (1737.0, 1759.0, 2),
    (1700.0, 1737.0, 3),
)

# 只有 RPM 字段缺失时才用到。目前实测：正交目录 8 个文件**都有** XnnnRPM，
# 因此本表预期为空；保留结构是为了万一遇到无 RPM 的记录时有明确交代。
_LOAD_FALLBACK: dict[str, int] = {}

# Batch-B：0.028 英寸那 8 个文件。实测 12 kHz 采样（谱上限 5.5~5.7 kHz 被 6 kHz 截止），
# 但 RMS 0.84~2.08 g（同子集其他故障记录 0.14~0.65 g）、峭度 0.4~0.87（其他记录常 >1），
# 判定为**另一批次、分布不同**，不进训练也不进测试（§F2 / D15）。
BATCH_B_PATHS = {
    "Ball/0028/B028_0.mat", "Ball/0028/B028_1.mat",
    "Ball/0028/B028_2.mat", "Ball/0028/B028_3.mat",
    "Inner Race/0028/IR028_0.mat", "Inner Race/0028/IR028_1.mat",
    "Inner Race/0028/IR028_2.mat", "Inner Race/0028/IR028_3.mat",
}

# Batch-B 记录没有 RPM 字段，也拿不到载荷 —— 它们不进训练/测试，载荷记 -1 作哨兵。
LOAD_UNKNOWN = -1


@dataclass(frozen=True)
class RecordMeta:
    """一条 CWRU 记录的标签与来源。"""

    record: str          # B007_0 / 144 / normal_2
    kind: str            # Normal / IR / OR@6 / OR@3 / OR@12 / Ball
    state: str           # 四分类标签：Normal / IR / OR / Ball
    size_inch: float | None   # 0.007 / 0.014 / 0.021 / 0.028；Normal 为 None
    load: int            # 0~3，来自 RPM 反推（正常基线来自文件名末位）
    rpm: float | None    # 实测转速；Normal 的 normal_1/normal_2 无该字段
    path: Path
    rel: str             # 相对子集根的路径
    batch: str           # "A"（主集）/ "B"（0.028，另一批次）
    n_de: int            # 该记录有效 DE 采样点数（已处理多段记录）
    n_de_keys: int       # 文件里 DE 段数，>1 表示这是个多记录文件

    @property
    def cell(self) -> tuple[str, float | None]:
        """三维分层的单元键 = (类型, 尺寸)。"""

        return (self.kind, self.size_inch)

    @property
    def size_label(self) -> str:
        return "—" if self.size_inch is None else f"{self.size_inch:.3f} in"

    @property
    def windows(self) -> int:
        """按 4096 点非重叠切分的窗口数。"""

        return self.n_de // 4096


def _size_from_thou(thou: str) -> float:
    return int(thou) / 1000.0


def load_from_rpm(rpm: float | None) -> int | None:
    """转速 -> 载荷档；不在任何已知带内返回 None。"""

    if rpm is None:
        return None
    for lo, hi, load in _LOAD_BANDS:
        if lo <= rpm < hi:
            return load
    return None


def de_time_keys(mat: dict) -> list[str]:
    """按数字序返回文件里所有 `_DE_time` 键。"""

    return sorted(k for k in mat if k.endswith("_DE_time"))


def expected_de_key(mat: dict) -> str:
    """挑出"这条记录"对应的 DE 段。

    多段文件（实测 `normal_1.mat` 同时含 X097 与 X098）里，**最后一段**是文件所代表的
    那条记录；直接取第一段会与相邻文件重复计数。单段文件返回唯一那一段。
    """

    keys = de_time_keys(mat)
    if not keys:
        raise ValueError("文件内没有 *_DE_time 通道")
    return keys[-1]


def _rpm_of(mat: dict) -> float | None:
    for k in mat:
        if k.upper().endswith("RPM"):
            return float(np.asarray(mat[k]).ravel()[0])
    return None


def iter_12k_de_records() -> Iterator[RecordMeta]:
    """遍历 12k DE 故障子集 + 正常基线，产出全部记录（含 Batch-B）。

    每个文件只 open 一次：拿 RPM、拿 DE 段数与长度。
    """

    if CWRU_12K_DE.exists():
        for p in sorted(CWRU_12K_DE.rglob("*.mat")):
            rel = p.relative_to(CWRU_12K_DE).as_posix()
            parts = rel.split("/")
            stem = p.stem
            mat = loadmat(p)
            keys = de_time_keys(mat)
            rpm = _rpm_of(mat)
            n_de = int(np.asarray(mat[expected_de_key(mat)]).size)

            m = _FAULT_RE.match(stem)
            if m:
                size = _size_from_thou(m.group("size"))
                batch = "B" if rel in BATCH_B_PATHS else "A"
                load = load_from_rpm(rpm)
                if load is None:
                    load = _LOAD_FALLBACK.get(rel)
                if load is None:
                    if batch == "B":
                        # Batch-B 无 RPM 字段（实测），载荷不可得；不进训练/测试，记哨兵。
                        load = LOAD_UNKNOWN
                    else:
                        raise ValueError(
                            f"{rel}: 主集记录的载荷无法确定（rpm={rpm}，回退表也没有）——"
                            "不允许静默猜一个载荷档"
                        )
                code = m.group("kind")
                if code == "B":
                    kind, state = "Ball", "Ball"
                elif code == "IR":
                    kind, state = "IR", "IR"
                else:
                    kind, state = "OR" + _OR_POSITION.get(parts[1], "?"), "OR"
                yield RecordMeta(stem, kind, state, size, load, rpm, p, rel,
                                 batch, n_de, len(keys))
                continue

            if _NUMERIC_RE.match(stem):
                size = _size_from_thou(parts[-2])
                kind = "OR" + _OR_POSITION.get(parts[1], "?")
                load = load_from_rpm(rpm)
                if load is None:
                    load = _LOAD_FALLBACK.get(rel)
                if load is None:
                    raise ValueError(f"{rel}: 纯数字文件名且无法从 rpm 定档（rpm={rpm}）")
                yield RecordMeta(stem, kind, "OR", size, load, rpm, p, rel, "A",
                                 n_de, len(keys))
                continue

            raise ValueError(f"{rel}: 文件名不符合任何已知命名规则")

    if CWRU_NORMAL.exists():
        for p in sorted(CWRU_NORMAL.glob("normal_*.mat")):
            m = _NORMAL_RE.match(p.stem)
            if not m:
                raise ValueError(f"{p.name}: 正常基线文件名不符合 normal_N")
            mat = loadmat(p)
            keys = de_time_keys(mat)
            rpm = _rpm_of(mat)
            n_de = int(np.asarray(mat[expected_de_key(mat)]).size)
            yield RecordMeta(p.stem, "Normal", "Normal", None, int(m.group("load")),
                             rpm, p, f"Normal Baseline/{p.name}", "A", n_de, len(keys))


def split_stratified(records: list[RecordMeta]) -> tuple[list[RecordMeta], list[RecordMeta]]:
    """三维分层划分（D15）：每个故障 (类型,尺寸) 单元各取 1 条进测试集。

    取哪一条的规则是**确定性轮转**，不用随机数：
        第 c 个单元取 `load == c % 4` 的那一条（c = 单元排序序号）。
    16 个单元里每种载荷各被选中 4 次 ⇒ 测试集载荷分布恰好均衡，且每个
    (类型,尺寸) 单元必有 1 条记录进测试集。

    正常基线是 4 条平铺（load = 0/1/2/3），不构成"每档 4 条"的单元，
    按同样规则当第 0 号单元处理（取 load 0 的 normal_0）。
    """

    cells: dict[tuple[str, float | None], list[RecordMeta]] = {}
    for r in records:
        if r.load == LOAD_UNKNOWN:
            raise ValueError(f"{r.rel}: 载荷未知的记录不能进分层划分（Batch-B 应先行剔除）")
        cells.setdefault(r.cell, []).append(r)

    test: list[RecordMeta] = []
    train: list[RecordMeta] = []
    for idx, key in enumerate(sorted(cells, key=lambda k: (k[0], -1.0 if k[1] is None else k[1]))):
        group = sorted(cells[key], key=lambda r: r.load)
        by_load = {r.load: r for r in group}
        target = idx % 4
        if target not in by_load:
            raise ValueError(f"单元 {key} 缺少载荷 {target}（实有 {sorted(by_load)}）")
        for r in group:
            (test if r is by_load[target] else train).append(r)
    return train, test


def kfold_stratified(records: list[RecordMeta], k: int = 5,
                     holdout_load: int = 2) -> list[tuple[list[RecordMeta], list[RecordMeta]]]:
    """**确定性轮转**的 k 折划分：每折的验证集在 16 个 (类型,尺寸) 单元上各留 1 条。

    与 `split_stratified` 同源，只是轮转偏移不同：设最终测试集占用的是 `holdout_load`
    那一档（D15 里第 c 个单元取 load == c % 4，等价于按单元分组后每 4 个单元覆盖一次各载荷），
    交叉验证就用另外 k 档。这样：

      * 每折验证集 = 16 条记录（每个 (类型,尺寸) 单元各 1 条）⇒ **不会出现"某类某个尺寸
        整折缺席"**。这正是初版 `StratifiedGroupKFold` 翻车的点：它把滚动体的三个尺寸
        同时留出（折 2），模型当然判不出尺寸。
      * 同一单元内，被留出的那条与训练池里的 3 条**载荷不同** ⇒ 验证是"换载荷"的，
        是比"同载荷留出"更严的泛化检验（不是漏洞，但必须如实写进文档）。
      * 不用随机数：同样的清单跑一百次，折次完全一致。

    返回 [(train_records, val_records), ...]，长度 k。
    """

    cells: dict[tuple[str, float | None], list[RecordMeta]] = {}
    for r in records:
        cells.setdefault(r.cell, []).append(r)
    keys = sorted(cells, key=lambda kk: (kk[0], -1.0 if kk[1] is None else kk[1]))

    folds: list[tuple[list[RecordMeta], list[RecordMeta]]] = []
    for fold in range(k):
        val, tr = [], []
        for ci, key in enumerate(keys):
            group = sorted(cells[key], key=lambda r: r.load)
            # 测试集用 (ci % 4 == holdout_load) 之外的偏移，避免与最终测试集撞车
            offset = (ci + fold) % 4
            if offset == holdout_load:
                offset = (offset + 1) % 4
            target = group[offset % len(group)].load
            for r in group:
                (val if r.load == target else tr).append(r)
        folds.append((tr, val))
    return folds


def kfold_in_pool(records: list[RecordMeta], k: int = 3) -> list[tuple[list[RecordMeta], list[RecordMeta]]]:
    """在**已切好的训练池**内做确定性 k 折轮转（训练池 = 主集剔除最终测试集后的 42 条）。

    训练池里每个 (类型,尺寸) 单元通常只剩 3 条（4 条减去 1 条测试记录），所以 k 取 3：
    第 f 折把单元内按载荷排序的第 `(单元序号 + f) % 3` 条留作验证 ⇒
      * 每折验证集在**每个单元**上都有 1 条 ⇒ 不会出现"某类某个尺寸整折缺席"；
      * 留出的那条与训练池里其余 2 条**载荷不同** ⇒ 换载荷泛化检验；
      * 无随机数，可复现。
    """

    cells: dict[tuple[str, float | None], list[RecordMeta]] = {}
    for r in records:
        cells.setdefault(r.cell, []).append(r)
    keys = sorted(cells, key=lambda kk: (kk[0], -1.0 if kk[1] is None else kk[1]))

    folds: list[tuple[list[RecordMeta], list[RecordMeta]]] = []
    for fold in range(k):
        val: list[RecordMeta] = []
        tr: list[RecordMeta] = []
        for ci, key in enumerate(keys):
            group = sorted(cells[key], key=lambda r: r.load)
            if len(group) < 2:
                tr.extend(group)
                continue
            pick_rel = group[(ci + fold) % len(group)].rel   # 按 rel 比对，不用 is（见 H6 的坑）
            for r in group:
                (val if r.rel == pick_rel else tr).append(r)
        folds.append((tr, val))
    _check_folds(records, folds, k)
    return folds


def _check_folds(records: list[RecordMeta], folds: list[tuple[list[RecordMeta], list[RecordMeta]]],
                 k: int) -> None:
    """折体检：验证集必须覆盖每个 (类型,尺寸) 单元，且每条记录**恰好**被验证一次。

    这条检查是为了堵上一类"静默退化"：某个折因为比对写错（例如用了 `is` 比对象身份）
    只留下 2 条记录 —— 训练照样跑完、指标照样好看，但交叉验证已经没有意义了。
    """

    cells = {r.cell for r in records}
    seen: dict[str, int] = {}
    for fi, (tr, va) in enumerate(folds, start=1):
        val_cells = {r.cell for r in va}
        missing = cells - val_cells
        if missing:
            raise ValueError(f"折 {fi} 的验证集缺少单元 {sorted(map(str, missing))}")
        if not va:
            raise ValueError(f"折 {fi} 的验证集为空")
        if set(r.rel for r in tr) & set(r.rel for r in va):
            raise ValueError(f"折 {fi} 的 train/val 有重叠记录")
        for r in va:
            seen[r.rel] = seen.get(r.rel, 0) + 1
    for r in records:
        if seen.get(r.rel, 0) != 1:
            raise ValueError(f"记录 {r.rel} 在 {k} 折里被验证了 {seen.get(r.rel, 0)} 次（期望 1 次）")


def self_check(records: list[RecordMeta]) -> list[str]:
    """体检：故障单元载荷完整性、Batch-B 是否被隔离。返回问题列表（空 = 通过）。"""

    problems: list[str] = []
    cells: dict[tuple[str, float | None], list[RecordMeta]] = {}
    for r in records:
        cells.setdefault(r.cell, []).append(r)

    for key, group in sorted(cells.items(), key=lambda kv: str(kv[0])):
        if key[0] == "Normal":
            if len(group) != 4:
                problems.append(f"正常基线有 {len(group)} 条（期望 4）")
            continue
        if key[0].endswith("?"):
            problems.append(f"单元 {key} 的外圈位置代号无法识别")
        b_group = [r for r in group if r.batch == "B"]
        if b_group:
            # Batch-B 单列，不参与主集单元完整性检查
            continue
        loads = sorted(r.load for r in group)
        if len(group) != 4:
            problems.append(f"单元 {key} 有 {len(group)} 条记录（期望 4）")
        if loads != [0, 1, 2, 3]:
            problems.append(f"单元 {key} 载荷分布 {loads}（期望 [0,1,2,3]）")
    return problems


def main() -> int:
    import sys
    from collections import Counter

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    all_recs = list(iter_12k_de_records())
    print(f"共发现 {len(all_recs)} 条记录"
          f"（故障 {sum(1 for r in all_recs if r.kind != 'Normal')} + 正常 "
          f"{sum(1 for r in all_recs if r.kind == 'Normal')}）")
    print("类型分布：", dict(Counter(r.kind for r in all_recs)))
    print("批次分布：", dict(Counter(r.batch for r in all_recs)))
    multi = [r for r in all_recs if r.n_de_keys > 1]
    if multi:
        print("多段记录文件（只取最后一段，避免重复计数）：")
        for r in multi:
            print(f"    {r.rel:34s} DE 段数={r.n_de_keys} 取到 {r.n_de} 点 / {r.windows} 窗口")

    problems = self_check(all_recs)
    main_set = [r for r in all_recs if r.batch == "A"]
    print(f"\n主集 A：{len(main_set)} 条 / {sum(r.windows for r in main_set)} 窗口")
    print(f"Batch-B：{sum(1 for r in all_recs if r.batch == 'B')} 条 / "
          f"{sum(r.windows for r in all_recs if r.batch == 'B')} 窗口（不进训练也不进测试）")

    train, test = split_stratified(main_set)
    print(f"\n划分结果：train {len(train)} 条 / {sum(r.windows for r in train)} 窗口"
          f"，test {len(test)} 条 / {sum(r.windows for r in test)} 窗口")
    print("  test 载荷分布：", dict(Counter(r.load for r in test)))
    print("  test 类型分布：", dict(Counter(r.kind for r in test)))
    for r in sorted(test, key=lambda r: (r.kind, -1.0 if r.size_inch is None else r.size_inch)):
        print(f"    test {r.rel:40s} {r.kind:6s} {r.size_label:9s} "
              f"load={r.load} rpm={r.rpm} {r.windows:3d} 窗口")

    print("\n体检：", "通过" if not problems else problems)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
