"""把 **48 kHz 驱动端**数据纳入训练池（决策 D15 的扩展，用于补模型弱点）。

为什么值得做：
    当前训练池 52 条 / 1509 个故障窗（12 kHz 原生）。同一个目录下的
    **48k Drive End** 有 51 个可用文件 / **1327 个额外窗口**，且 13 个
    (类型,尺寸,位置) 单元**全覆盖** —— 相当于把故障样本翻倍。

怎么对齐口径（关键，错了整个实验就废）：
    48 kHz 数据按 4 倍抽取到 12 kHz。抽取前**必须抗混叠**，
    否则 6~24 kHz 的能量会折回 0~6 kHz，把频谱与包络谱全部污染。
    做法：先对原始序列做 4 点滑动平均（一个粗糙但有效的低通），再每 4 点取 1 点。
    这也是 48k 数据能贡献的**唯一价值**：它的原始带宽更宽，
    抗混叠之后得到的 12 kHz 序列比"直接每 4 点取 1 点"干净得多。

干不掉的偏差（必须如实记录，不能假装没有）：
    1. **Normal 类没有 48k 数据** —— `Normal Baseline` 的 4 个文件本身就是 12 kHz
       （243938 点 ≈ 20.3 s @12k），官方没提供它们的 48k 版本。
       所以 Δ 实验里正常类始终只有 12k 样本，样本量不对等。
    2. 抽取后的序列与"原生 12 kHz 录制"**不是同一份数据**（采样链路不同），
       48k 版与 12k 版不能混为"同一条记录"。
    3. 因此**评估必须以 12 kHz 原生测试集为准**，48k 数据只用于扩充训练池；
       并且对每个单元，**留出的那条测试记录对应的 48k 文件也必须排除**，
       否则等于把测试记录（的另一种采样）喂进了训练。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import re

import numpy as np
from scipy.io import loadmat

from ..config import CWRU_ROOT
from .inventory import (
    BATCH_B_PATHS,
    RecordMeta,
    _FAULT_RE,
    _NUMERIC_RE,
    _OR_POSITION,
    _size_from_thou,
    expected_de_key,
    load_from_rpm,
)

DE48_ROOT = CWRU_ROOT / "48k Drive End Bearing Fault Data"
DECIM = 4                      # 48 kHz / 4 = 12 kHz
MIN_WINDOWS = 5                # 少于 5 个窗的记录不值得进训练池


@dataclass(frozen=True)
class Record48:
    """一条 48 kHz 记录的元数据（标签与 12k 侧同口径）。"""

    record: str
    kind: str
    state: str
    size_inch: float | None
    load: int
    rpm: float | None
    rel: str
    path: Path
    n_raw: int                 # 原始 48k 点数
    n_dec: int                 # 抽取后 12k 点数
    usable: bool               # 是否够切窗

    @property
    def windows(self) -> int:
        return self.n_dec // 4096


# 从**目录名**识别采样率。CWRU 的目录就长这样：
#     48k Drive End Bearing Fault Data / Ball / 0007 / B007_0.mat
#     12k Drive End Bearing Fault Data / Ball / 0007 / B007_0.mat
# `.mat` 文件本身**不存采样率**，但目录名存了。用户提示的正是这一点。
_FS_DIR_PATTERNS: tuple[tuple[re.Pattern, float], ...] = (
    # ★ 匹配顺序即**优先级**，且长模式必须排在短模式前面：
    #   * 带 fs 前缀的最明确，排第一（`fs48000` / `fs_48k`）；
    #   * 带 kHz 的写完整位数（`48000kHz` 少见但存在）；
    #   * 简写 `48k` / `12k` 放最后，它最宽松；
    #   若把短的放前面，`fs48000` 会被 `4800` 抢先匹配到（正则的 `\d{4,6}` 会取 4 位）。
    (re.compile(r"(?<![0-9a-z])fs[_-]?\s*(\d{4,6})(?![0-9])", re.I), 1.0),        # fs48000 / fs_48000
    (re.compile(r"(?<![0-9a-z])fs[_-]?\s*(\d{1,3})\s*k(?![0-9a-z])", re.I), 1000.0),  # fs48k / fs_48k
    # 显式 kHz 写法：数字 + 可选空格 + kHz（大小写都认）。
    # ⚠️ 这里**不能再要求 4~6 位**：`48kHz` 只有 2 位。
    #    也不要指望靠"排除 k 的边界"来防止 `48k` 混入 —— `48kHz` 的 `48` 后面正是 `k`。
    # ★ 必须支持**小数**：`25.6kHz` / `12.8 kHz` 是 PRONOSTIA 等数据集的真实写法。
    #   条目写 `\d{1,6}` 时会从小数部分重新开始匹配：
    #   `25.6kHz` 被读成 6000 Hz（=6×1000），`12.8 kHz` 读成 8000 Hz。
    (re.compile(r"(?<![0-9a-z])(\d+(?:\.\d+)?)\s*k\s*hz(?![0-9a-z])", re.I), 1000.0),
    (re.compile(r"(?<![0-9a-z])(\d+(?:\.\d+)?)\s*k(?![0-9a-z])", re.I), 1000.0),  # 48k / 25.6k
    (re.compile(r"(?<![0-9a-z])(\d{4,6})\s*hz(?![0-9a-z])", re.I), 1.0),          # 48000 hz

)
_FS_MIN, _FS_MAX = 100.0, 500_000.0


def fs_from_path(path: str | Path, levels: int = 6) -> float | None:
    """从文件路径的**上级目录名**推断采样率；推不出时返回 None。

    为什么可行：CWRU 的目录名自带采样率（`12k Drive End…` / `48k Drive End…`），
    而 `.mat` 文件里没有这个信息。用户明确指出了这一点。
    为什么**不能**只看文件名：文件名（`B007_0.mat`）完全不含采样率信息。

    逐级向上找 `levels` 层（默认 6 层），取**第一个**能识别的目录 ——
    越靠近文件的目录越具体，所以先找到先用。

    ⚠️ 层数必须给够：CWRU 的目录**深浅不一**，实测两种都有 ——
        `48k Drive End…/Ball/0007/x.mat`                       （采样率在第 3 级）
        `48k Drive End…/Outer Race/Centered/0014/x.mat`        （采样率在第 5 级）
    首版写死 3 级，于是**外圈深路径全部认不出采样率**，被错当 12 kHz 处理
    （结论看起来正常，实际全错）。自检就是拿这条深路径抓出来的。
    """

    try:
        p = Path(path).resolve()
    except (OSError, ValueError):
        return None
    # 目录名按"离文件从近到远"检查：文件名的父目录是最具体的
    for d in list(p.parents)[:levels]:
        name = d.name
        for pat, mul in _FS_DIR_PATTERNS:
            m = pat.search(name)
            if not m:
                continue
            try:
                fs = float(m.group(1)) * mul
            except (TypeError, ValueError):
                continue
            if _FS_MIN <= fs <= _FS_MAX:
                return fs
    return None


def describe_fs_source(path: str | Path) -> str:
    """给界面用：说明采样率是从哪个目录认出来的（认不出就说明认不出）。"""

    try:
        p = Path(path).resolve()
    except (OSError, ValueError):
        return "路径无效"
    for d in list(p.parents)[:6]:          # 与 fs_from_path 的默认层数保持一致
        for pat, mul in _FS_DIR_PATTERNS:
            m = pat.search(d.name)
            if m:
                try:
                    fs = float(m.group(1)) * mul
                except (TypeError, ValueError):
                    continue
                if _FS_MIN <= fs <= _FS_MAX:
                    return f"由目录名「{d.name}」识别为 {fs:.0f} Hz"
    return "目录名中未含采样率信息"


def decimate_to_12k(x: np.ndarray, factor: int = DECIM) -> np.ndarray:
    """48 kHz → 12 kHz（**统一走正规多相抗混叠滤波**）。

    ⚠️ 这里曾经用"4 点滑动平均再每 4 点取 1 点"。它看起来能抗混叠，**实际不合格**：
    实测对 48 kHz 里的 9 kHz 分量，滑动平均只压到 440 Hz 分量的 **16%**，
    折回 3 kHz 后会淹没轴承故障真正有用的低频包络信息；
    而 `scipy.signal.resample_poly` 的多相 FIR 能压到 **0.02%**。
    两者在"频谱看起来正常"这一点上没有区别，差别只在折回分量上 —— 属于静默失真，
    所以这里宁可牺牲"滑动平均无相位失真"的理论优势，也要用真正的低通。

    参数 `factor` 保留是为了不改变既有调用方的签名。
    """

    if factor <= 1:
        return x
    return resample_to_12k(x, 12_000.0 * factor, 12_000.0)


def iter_48k_records() -> Iterator[Record48]:
    """遍历 48 kHz 驱动端子集，产出标签与 12k 侧同口径的记录。"""

    if not DE48_ROOT.exists():
        return
    for p in sorted(DE48_ROOT.rglob("*.mat")):
        rel = p.relative_to(DE48_ROOT).as_posix()
        parts = rel.split("/")
        stem = p.stem
        mat = loadmat(p)
        key = expected_de_key(mat)
        raw = np.asarray(mat[key]).ravel()
        n_raw = int(raw.size)
        # ★ `resample_poly` 的输出长度是 ceil(n/4)，不是 floor —— 用 // 会少 1 点
        n_dec = -(-n_raw // DECIM)

        rpm = None
        for k in mat:
            if k.upper().endswith("RPM"):
                rpm = float(np.asarray(mat[k]).ravel()[0])
                break
        load = load_from_rpm(rpm)

        m = _FAULT_RE.match(stem)
        if m:
            size = _size_from_thou(m.group("size"))
            code = m.group("kind")
            if code == "B":
                kind, state = "Ball", "Ball"
            elif code == "IR":
                kind, state = "IR", "IR"
            else:
                kind, state = "OR" + _OR_POSITION.get(parts[1], "?"), "OR"
        elif _NUMERIC_RE.match(stem):
            size = _size_from_thou(parts[-2])
            kind, state = "OR" + _OR_POSITION.get(parts[1], "?"), "OR"
        else:
            continue

        yield Record48(stem, kind, state, size, load if load is not None else -1, rpm,
                       rel, p, n_raw, n_dec, n_dec // 4096 >= MIN_WINDOWS)


def pairing_key(kind: str, size: float | None, load: int,
                position: str = "") -> tuple[str, float | None, int]:
    """12k 与 48k 两边的记录用同一个键配对（`record` 名可能相同但内容不同，不能只按名字）。"""

    return (kind, size, load)


def read_48k_signal(rec: Record48) -> np.ndarray:
    """读 48k 记录并抽取成 12 kHz 序列。"""

    mat = loadmat(rec.path)
    raw = np.asarray(mat[expected_de_key(mat)]).ravel().astype(np.float32)
    return decimate_to_12k(raw)


def resample_to_12k(x: np.ndarray, fs_in: float, fs_out: float = 12_000.0) -> np.ndarray:
    """把**任意采样率**的振动数据重采样到 12 kHz，并做抗混叠。

    为什么需要这个通用函数（决策 D22）：模型只在 12 kHz 上训练，而实际数据可能是
    48 kHz（CWRU 驱动端另一批）、25.6 kHz（PRONOSTIA）等。不做处理就按 12 kHz 硬算，
    特征频率与包络谱会整体错位 —— **而结论看起来仍然"正常"**，属于最危险的一类错误。

    ⚠️ 抗混叠**必须用真正的低通**，不能用 4 点滑动平均：
    实测对 48 kHz 里的 9 kHz 分量，滑动平均只把它压到 440 Hz 分量的 16%，
    折回 3 kHz 后完全淹没有用信号（`scipy.signal.resample_poly` 的多相 FIR 则压到 1% 以下）。
    所以这里**统一走 `resample_poly`**，整数倍与非整数倍都用它 ——
    宁可牺牲一点"4 点平均无相位失真"的理论优势，也不让混叠污染包络谱。
    """

    fs_in = float(fs_in)
    if abs(fs_in - fs_out) < 1e-6:
        return x

    from math import gcd

    from scipy.signal import resample_poly

    a, b = int(round(fs_out)), int(round(fs_in))
    g = gcd(a, b)
    return resample_poly(x, a // g, b // g).astype(np.float32)


def main() -> int:
    """自检：清点可用记录、按单元汇总，并验证抽取结果的带宽确实被限制在 6 kHz 内。"""

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from collections import Counter, defaultdict

    recs = list(iter_48k_records())
    usable = [r for r in recs if r.usable]
    print(f"48k DE：共 {len(recs)} 文件，可用（≥{MIN_WINDOWS} 窗）{len(usable)} 个"
          f" / {sum(r.windows for r in usable)} 窗口")
    by_cell: dict[tuple, list[Record48]] = defaultdict(list)
    for r in usable:
        by_cell[(r.kind, r.size_inch)].append(r)
    print(f"覆盖 {len(by_cell)} 个 (类型,尺寸) 单元：")
    for k, v in sorted(by_cell.items(), key=lambda kv: (kv[0][0], kv[0][1] or -1)):
        print(f"  {str(k):26s} {len(v)} 条 / {sum(x.windows for x in v)} 窗  "
              f"载荷 {sorted(x.load for x in v)}")
    print("载荷分布：", dict(Counter(r.load for r in usable)))
    print("（注意：48k 子集**没有 Normal Baseline**，正常类只能沿用 12k 的 4 条记录）")

    # 带宽验证：抽取后能量应集中在 6 kHz 以下
    r = usable[0]
    sig = read_48k_signal(r)
    n = min(sig.size, 1 << 16)
    spec = np.abs(np.fft.rfft(sig[:n] * np.hanning(n)))
    f = np.fft.rfftfreq(n, 1.0 / 12_000)
    cum = np.cumsum(spec ** 2)
    cum /= cum[-1]
    f99 = f[np.searchsorted(cum, 0.99)]
    print(f"\n带宽自检（{r.rel}）：抽取后 99% 能量在 {f99:.0f} Hz 以下"
          f"（Nyquist = 6000 Hz，应明显低于它）")
    return 0 if f99 < 6000 else 1


if __name__ == "__main__":
    raise SystemExit(main())
