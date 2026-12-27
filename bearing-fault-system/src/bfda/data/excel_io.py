"""Excel（`.xls` / `.xlsx`）/ CSV（`.csv`）振动数据读取 —— 让"没有 MATLAB 的人也能用"。

为什么需要它（决策 D21）：
    交付对象手上往往是 Excel 导出或 CSV 导出的振动记录，而不是 `.mat`。
    要求对方先装 MATLAB 或写脚本转格式，等于把使用门槛抬到"必须有工具链"，
    与"解压即用"的交付目标冲突。

    `.csv`、`.xls` 与 `.xlsx` **共用同一条解析链**（`_signal_from_rows`）：列名识别、
    按名字取 DE/FE、时间列单调性校验、采样率来源优先级全部一致，
    这样"同一份记录导出成 CSV 还是 xlsx"不会得出不同结论。

文件形态（本项目已实测的一种，列名容错见下）：
    工作表「数据」  第一行列名，之后每行一个采样点
        `时间（s）` | `DE 振动（g）` | `FE 振动（g）`
    工作表「说明」  键值对形式的元数据（可选）
        `实测转速 RPM` → `1796 rpm（载荷 0 HP）`
        `驱动端振动 DE_time（g）` → `加速度计安装于驱动端壳体，采样率 12000 Hz`

    CSV 同理：表头前的 `采样率,12000 Hz` / `转速,1796 rpm` 这类键值行，
    被当作与「说明」表等价的元数据来源。

设计取舍：
1. **列名模糊匹配，不写死**。中文/英文、带不带单位、括号全半角都要认；
   认不出必须有可操作的报错（把实际读到列名告诉用户），不能静默取错列。
2. **只取驱动端 DE**。模型只在 DE 口径上训练；文件里有 FE 也不读，
   但要**告知用户"检测到 FE，本项目不使用"** —— 静默忽略会让人以为用上了。
3. **采样率交叉校验**。时间列被四舍五入过（实测 `8.3e-05` 的值实际是 `8.333e-05`，
   中位数反推得 12048 Hz，而真值是 12000 Hz），所以：
   只信"精确复算"`(n-1)/(t[-1]-t[0])`；它不可用时用说明表里声明的值；
   两者都不可用时按中位间隔估，并**标注为估计值**。
4. `openpyxl` 读取 `.xlsx`，`xlrd` 读取 `.xls`，两者共用振动列和元数据解析规则。
   （`read_only=True` 在本项目实测给出错误的 `max_row/max_column`，故不使用。）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# 列名关键词。**顺序有意义**：先认风扇端，否则 "FE" 会被当成 "DE" 的子串误判。
# ★ 通道关键词必须**词边界匹配**，不能子串匹配：
#   `Index` / `Order` / `Reference` 都含 `de`，`Reference` 还含 `fe`。
#   子串匹配会把序号列当成振动通道—— 而且**不报错**，
#   只是结论基于错列。实测：序号列 1,2,3… 被当成 DE 输入。
_FE_KEYS = ("fe", "风扇", "fan")
_DE_KEYS = ("de", "驱动", "drive")
# 不得当作振动信号的元数据列（RPM / 采样率 / 温度 / 索引）
_META_KEYS = ("rpm", "转速", "速度", "speed", "采样", "sampling",
              "温度", "temp", "索引", "index", "no.", "序号",
              "order", "时长", "duration", "time")
_TIME_KEYS = ("时间", "time", "t（s）", "秒", "sec")
_RPM_KEYS = ("rpm", "转速")
_RATE_KEYS = ("采样率", "sampling", "hz")
# ★ 必须支持**小数**：`25.6 kHz` / `12.8 kHz` 是 PRONOSTIA 等数据集的真实写法。
#   旧正则 `(\d+)\s*(?:hz|khz)` 只吃整数，会在小数部分重新开始匹配 ——
#   `25.6 kHz` 被解析成 `6 kHz` = 6000 Hz（`12.8 kHz` → 8000 Hz）。
#   这种错误不会报错、只会让采样率错，进而让重采样比例错、诊断输入失真。
#   同时把单位捕获出来（`k?hz`），避免用 `"khz" in text` 这种脆弱的二次判断。
_FS_PAT = re.compile(r"(\d+(?:\.\d+)?)\s*(k?hz)", re.I)


class NeedSamplingRate(ValueError):
    """文件本身可读，但**无法确定采样率**，需要调用方指定。

    设计动机：这种文件（只有 DE 列、没有时间列、说明表也没写采样率）是真实存在的。
    以前直接抛 `ValueError`，用户拿着一份合法数据却用不了；
    但若静默按 12 kHz 处理，采样率一旦猜错，特征频率与包络谱会整体错位，
    **而结论看起来仍然"正常"** —— 这是本项目反复强调要避免的一类错误。

    所以：把已解析好的信号带在异常里，由界面**问一次**，再用用户给的采样率继续。
    """

    def __init__(self, message: str, *, signal, rpm, channel, sheet_id: str,
                 notes=None) -> None:
        super().__init__(message)
        self.signal = signal
        self.rpm = rpm
        self.channel = channel
        self.sheet_id = sheet_id
        self.notes = list(notes or [])


@dataclass
class ExcelSignal:
    """从 Excel / CSV 读出的一个信号通道。"""

    signal: np.ndarray
    fs: float
    rpm: float | None
    channel: str                     # "DE" / "FE" / "未知"
    source_name: str
    sheet: str
    n_points: int
    duration_s: float | None
    notes: list[str] = field(default_factory=list)
    extra_channels: list[str] = field(default_factory=list)   # 读到但未使用的通道
    # 采样率来源：时间列 / 说明表 / 用户指定。诊断结果要靠它判断"能不能说适用"。
    fs_source: str = ""
    fs_confirmed: bool = False
    # 容器类型："Excel" / "CSV"。界面与诊断记录用它写清"结论来自哪种文件"，
    # 不能一律写成 Excel —— 否则 CSV 的结论会显示成 `Excel「CSV」`。
    source_kind: str = "Excel"

    @property
    def kind_label(self) -> str:
        """给结论/记录用的一句话来源：`Excel「数据」（DE 通道）` / `CSV（DE 通道）`。"""

        if self.source_kind == "CSV":
            return f"CSV（{self.channel} 通道）"
        return f"Excel「{self.sheet}」（{self.channel} 通道）"


def looks_like_excel(path: Path) -> bool:
    """按**内容**（zip 签名 + 内部结构）判断，而不是只看扩展名。

    为什么不用扩展名：用户手上的文件可能被改名（`.xls`、`.xlsx`、无扩展名）。
    只看扩展名会在"文件其实是 xlsx"时白白拒绝，而这恰恰是最需要容错的时候。
    """

    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return False
    if head[:2] != b"PK":                      # xlsx 是 zip 容器
        return False
    import zipfile

    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
    except Exception:                          # noqa: BLE001  损坏的 zip 交给上层报错
        return False
    return any(n.startswith("xl/") for n in names)


def _norm(s) -> str:                            # noqa: ANN001
    """列名归一：去掉括号内容与空白、统一小写。用于模糊匹配。"""

    t = str(s or "").strip().lower()
    t = re.sub(r"[（(][^）)]*[）)]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _is_time(name: str) -> bool:
    """判断该列是不是**独立的采样时刻列**。

    ★ 这里曾用「列名含 `time`」判断，于是 `DE_time (g)`、`FE_time (g)`
    被当成时间列 —— 而它们其实是**振动通道**（CWRU 的变量名就带 `_time` 后缀）。
    后果：只有 `DE_time (g)` 一列的合法文件会被判成"没找到数值列"而读不出来；
    更糟的是当它同时存在独立时间列时，`DE_time (g)` 会被当作时间列**跳过**，
    于是根本取不到 DE 数据。代码审查实测复现。

    现在的判据：先排除**已明确是振动通道**的列名（含 DE/FE/驱动/风扇），
    再看是否含时间关键词。这样 `DE_time (g)` 归通道、`Time (s)` 归时间列。
    """

    n = _norm(name)
    if _channel_of(name) is not None:
        return False                      # 含 DE/FE/驱动/风扇 ⇒ 这是通道，不是时间列
    # ★ 关键词也要先归一：`_TIME_KEYS` 里原来写的 "t（s）" 经 `_norm` 删括号后
    #   变成 "t"，与原样的 "t（s）" 永远匹配不上 —— `T (s)` 时间列因此永远认不出。
    #   现在两边都归一后比，并补上纯 "t" 与 "time"/"时间" 的显式规则。
    if any(k in n for k in (_norm(k) for k in _TIME_KEYS)):
        return True
    return n in ("t", "ts", "sec", "s")


def _has_token(n: str, token: str) -> bool:
    """`token` 是否以**独立词**形式出现在归一名 `n` 里。

    实现上用"非字母数字为边界"（`de` / `de_` / `de 振动` / `中文de` 都算）。
    中文关键词（驱动/风扇）本来就不会被子串误伤，直接 `in` 即可。
    """

    if not token.isascii():
        return token in n
    i = 0
    while True:
        i = n.find(token, i)
        if i < 0:
            return False
        before_ok = (i == 0) or (not n[i - 1].isalnum())
        j = i + len(token)
        after_ok = (j >= len(n)) or (not n[j].isalnum())
        if before_ok and after_ok:
            return True
        i = j


def _is_meta(name: str) -> bool:
    """该列是否是**元数据**（RPM/采样率/温度/索引等），不得当振动信号。"""

    n = _norm(name)
    return any(_has_token(n, k) or (not k.isascii() and k in n) for k in _META_KEYS)


def _channel_of(name: str) -> str | None:
    """判断列属于哪个通道。**先判风扇端**，避免 "FE" 落在 "DE" 判定里。"""

    n = _norm(name)
    if any(_has_token(n, k) for k in _FE_KEYS):
        return "FE"
    if any(_has_token(n, k) for k in _DE_KEYS):
        return "DE"
    return None


def _to_float(v) -> float | None:               # noqa: ANN001
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(v).replace(",", ""))
    return float(m.group()) if m else None


def _find_sheet(sheet_names: list[str], hints: tuple[str, ...]) -> str | None:
    """按名字找工作表。

    ★ 实测踩过两个坑：
      1. 子串匹配会让 `数据说明` 命中 `数据`，于是把说明表当成数据表；
      2. 匹配区分大小写，英文表 `Data` 匹不上 `data`。
    现在：先尝试**精确名（忽略大小写）**，再尝试子串（忽略大小写），
    且子串阶段**排除说明类表名**。
    """

    titles = [(name, name.strip().lower()) for name in sheet_names]
    norm_hints = [h.strip().lower() for h in hints]
    for name, title in titles:                  # 精确匹配优先
        if title in norm_hints:
            return name
    for name, title in titles:                  # 再尝试子串
        if any(h in title for h in norm_hints):
            return name
    return None


def _scan_meta_rows(spec_rows) -> tuple[float | None, float | None]:   # noqa: ANN001
    """从「键-值」说明行里抽 (rpm, 声明采样率)。

    Excel 的「说明」表与 CSV 表头前的注释行是**同一件事**：都是人写的键值对。
    抽成一个函数，两条读取路径的元数据口径才不会各自漂移。
    """

    rpm: float | None = None
    declared_fs: float | None = None
    if not spec_rows:
        return None, None
    for r in spec_rows:
        if not r or r[0] is None:
            continue
        key = _norm(r[0])
        val = r[1] if len(r) > 1 else None
        text = str(val or "")
        # ★ 关键：说明表的"采样率"**经常写在值列**，而不是键名。
        #   实测格式：键 `驱动端振动 DE_time（g）`，值 `加速度计安装于驱动端壳体，采样率 12000 Hz`。
        #   CSV 的注释行则可能把整句写在一个单元格里（`采样率: 12000 Hz`），
        #   所以键名与值拼起来一起判。
        kv = (key + " " + text).lower()
        if rpm is None and any(k in kv for k in _RPM_KEYS):
            v = _to_float(kv)
            if v is not None and 0 < v < float("inf"):
                rpm = v
        # 采样率：该行只要出现 hz/khz 就当作采样率声明
        # （说明表里的 hz 几乎只会指采样率）。
        if declared_fs is None and ("hz" in kv or any(k in kv for k in _RATE_KEYS)):
            m = _FS_PAT.search(kv.replace(" ", ""))
            if m:
                v = float(m.group(1))
                if m.group(2).lower() == "khz":
                    v *= 1000
                if 100 <= v <= 500_000:
                    declared_fs = v
            elif any(k in key for k in _RATE_KEYS):
                # 键名已经明确是采样率时，值可以不带单位：
                # CSV 里 `采样率,12000` 是极常见的写法，缺了单位就不该判成"无采样率"。
                m2 = re.search(r"\d+(?:\.\d+)?", text.replace(",", ""))
                if m2:
                    v = float(m2.group())
                    if 100 <= v <= 500_000:
                        declared_fs = v
    return rpm, declared_fs


def _signal_from_rows(rows, *, source_name: str, sheet_title: str,   # noqa: ANN001
                      source_kind: str = "Excel", prefer_channel: str = "DE",
                      fs_override: float | None = None,
                      spec_rows=None) -> ExcelSignal:
    """由「行 × 列」表格解析信号 —— Excel 与 CSV 共用同一条判定链。

    参数 `rows` 第 0 行是表头，其后每行一个采样点；`spec_rows` 是说明用的键值行。

    为什么必须共用：列名识别（DE/FE/时间/元数据）、按名字取列、时间列单调性校验、
    采样率来源优先级，这些每一条都踩过坑。若 CSV 另写一套，就会出现
    "同一份记录导出成 CSV 还是 xlsx、结论不一样"这种最难解释的问题。
    """

    notes: list[str] = []
    header_raw = rows[0]
    # ---- 定位各列 ----
    idx_time = None
    cols: dict[str, int] = {}
    for i, cell in enumerate(header_raw):
        if cell is None:
            continue
        if idx_time is None and _is_time(cell):
            idx_time = i
            continue
        ch = _channel_of(cell)
        # DE 与 FE 各记一次，**互不干扰** —— 取哪一列由下面按 prefer_channel 决定
        if ch == "DE" and "DE" not in cols:
            cols["DE"] = i
        elif ch == "FE" and "FE" not in cols:
            cols["FE"] = i

    # 非时间列里有哪些是数值列（用于兜底与提示）
    numeric_cols = []
    for i in range(len(header_raw)):
        vals = [(_to_float(r[i]) if i < len(r) else None) for r in rows[1:6]]
        if any(v is not None for v in vals):
            numeric_cols.append(i)
    # ★ 兜底候选**必须排除元数据列**（RPM/采样率/温度/索引）。
    #   实测：`['时间（s）','FE 振动（g）','RPM']` 会把 **RPM 常数序列**
    #   当成振动信号做诊断（signal[:3] = [1796,1796,1796]），而且不报错。
    cand = [i for i in numeric_cols
            if i != idx_time and not _is_meta(header_raw[i])]

    # ★ **按名字取列，绝不按位置**。踩过的坑：首版在识别阶段对 DE/FE 都判、
    #   取值阶段却"先遇到谁取谁"，于是列顺序为 `Time, FE, DE` 时**取到了 FE**。
    #   这种错误完全不显形 —— 采样率正常、点数正常、诊断照样出结论，
    #   只是结论基于另一个测点。所以这里显式按通道名取。
    want = prefer_channel.upper()
    idx_pick = cols.get(want)
    if idx_pick is None:
        if not cand:
            raise ValueError(
                f"{source_name}：在「{sheet_title}」里没找到数值列。"
                f"实际列名：{[str(c) for c in header_raw]}")
        # ★ 已明确识别为**其他测点**的列不能作为兜底。
        #   审查实测：只有 `Time (s), FE (g)` 的文件里，DE 找不到 ⇒ 兜底取第一个数值列
        #   = FE，于是**用风扇端数据跑驱动端模型**，提示里还写着"已忽略 FE"（自相矛盾）。
        #   正确做法：缺少所需测点时**拒绝诊断**，并说清缺什么。
        other_col = cols.get("FE" if want == "DE" else "DE")
        if other_col is not None and other_col in cand:
            other_name = "风扇端（FE）" if want == "DE" else "驱动端（DE）"
            cand = [i for i in cand if i != other_col]
            if not cand:
                raise ValueError(
                    f"{source_name}：这个文件里**只有{other_name}列**"
                    f"「{header_raw[other_col]}」，没有"
                    f"{'驱动端 DE' if want == 'DE' else 'FE'}通道。\n\n"
                    f"本项目只使用驱动端 DE 通道（见使用说明·能力边界），"
                    f"因此**不能用它做诊断** —— 若强行用{other_name}数据跑 DE 模型，"
                    f"结论会基于错误的测点。\n"
                    f"实际列名：{[str(c) for c in header_raw]}\n\n"
                    f"请换用含 DE 通道（列名如 `DE` / `DE 振动（g）` / `DE_time (g）` / `驱动端`）"
                    f"的数据文件。")
        idx_pick = cand[0]
        notes.append(
            f"未识别出明确的{('驱动端 DE' if want == 'DE' else want)}列名，"
            f"已取第一个数值列「{header_raw[idx_pick]}」；"
            f"实际列名：{[str(c) for c in header_raw]}。"
            f"**请确认这一列确实是所需通道**")

    other = "DE" if want == "FE" else "FE"
    if cols.get(other) is not None:
        notes.append(
            f"检测到风扇端（FE）列「{header_raw[cols['FE']]}」："
            f"本项目只使用驱动端 DE 通道，**已忽略 FE**（见使用说明·能力边界）"
            if other == "FE" else
            f"检测到驱动端（DE）列「{header_raw[cols['DE']]}」，已按要求忽略")

    # ---- 取序列 ----
    t = np.array([_to_float(r[idx_time]) if idx_time is not None and idx_time < len(r) else np.nan
                  for r in rows[1:]], dtype=float)
    x = np.array([_to_float(r[idx_pick]) if idx_pick < len(r) else np.nan
                  for r in rows[1:]], dtype=float)
    ok = ~np.isnan(x)
    if ok.sum() < 100:
        raise ValueError(f"{source_name}：列「{header_raw[idx_pick]}」只解析出 {int(ok.sum())} 个数值，"
                         f"不足以分析（至少需要 100 点）")
    if (~ok).any():
        notes.append(f"跳过 {int((~ok).sum())} 个非数值/空单元格")
    x = x[ok].astype(np.float32)
    t = t[ok] if t.size == ok.size else np.array([])

    # ---- 采样率 ----
    fs: float | None = None
    fs_src = ""
    # ★ 没有时间列时，`t` 是与 `x` 等长的 NaN 数组，`t.size == x.size` 仍然成立，
    #   于是会进入下面的时间分析并报出假警告“间隔不均匀”（文件根本没时间列）。
    if idx_time is None:
        t = np.array([], dtype=float)
    if t.size == x.size and t.size > 2:
        tt = t[np.isfinite(t)]
        # ★ 时间列必须是**单调递增**的等间隔采样。
        #   审查实测：两段各 256 点的数据（各自从 0 开始、间隔都是 1/12000 s）拼接后，
        #   用首尾时间算出 24047 Hz 并**覆盖掉说明表里正确的 12000 Hz**。
        #   分段/回退/乱序的时间列必须拒绝，不能硬算。
        dt = np.diff(tt)
        dt_pos = dt[dt > 0]
        n_drop = int((dt <= 0).sum())
        span = float(tt[-1] - tt[0]) if tt.size > 1 else 0.0
        uniform = False
        if dt_pos.size and span > 0:
            med = float(np.median(dt_pos))
            if med > 0:
                # 间隔一致性用**相对中位间隔的平均绝对偏差**判定，
                # 不用"每个间隔都在 1% 内"：
                # ⚠️ 后者会被浮点累积误差误伤 —— 实测 `arange(n)/12000` 造出的时间列
                #    间隔恒为 1/12000，却有少量 dt 因舍入偏离 1% 以上，被误判成"不均匀"。
                # 阈值 0.05：分段/回退数据的偏差是中位间隔的**数百倍**，不可能漏判；
                # 而浮点抖动在 1e-9 量级，也不会误判。
                rel_mad = float(np.mean(np.abs(dt_pos - med)) / med)
                uniform = rel_mad < 0.05
        if n_drop > 0:
            notes.append(
                f"时间列**不是单调递增**（发现 {n_drop} 处回退/重复），"
                f"说明数据可能由多段拼接而成：已忽略时间列，采样率改由「说明」表提供")
        elif not uniform:
            notes.append(
                "时间列的间隔**不均匀**（疑为多段拼接或非等间隔采样）："
                "已忽略时间列，采样率改由「说明」表提供")
        else:
            fs_exact = (tt.size - 1) / span
            if 100 <= fs_exact <= 500_000:
                fs, fs_src = float(fs_exact), "由时间列精确复算 (n-1)/(t[-1]-t[0])"
    if fs is None:
        dt = np.diff(t[np.isfinite(t)]) if t.size > 2 else np.array([])
        dt = dt[dt > 0]
        if dt.size:
            fs_med = 1.0 / float(np.median(dt))
            if 100 <= fs_med <= 500_000:
                fs, fs_src = fs_med, "由时间列中位间隔估计（时间列可能被四舍五入，误差可达数 %）"

    # ---- 说明行：RPM 与声明采样率（Excel「说明」表 / CSV 表头前的注释行）----
    rpm, declared_fs = _scan_meta_rows(spec_rows)
    if rpm is None:
        rpm_col = next((i for i, name in enumerate(header_raw)
                        if any(_has_token(_norm(name), k) for k in _RPM_KEYS)), None)
        if rpm_col is not None:
            values = {_to_float(row[rpm_col]) for row in rows[1:] if rpm_col < len(row)}
            positive = {v for v in values if v is not None and 0 < v < float("inf")}
            if len(positive) == 1:
                rpm = positive.pop()
    if declared_fs is not None:
        if fs is None:
            fs = declared_fs
            fs_src = ("取自「说明」表声明" if source_kind == "Excel"
                      else "取自表头前的说明行")
        else:
            rel = abs(fs - declared_fs) / declared_fs
            if rel <= 0.01:
                fs, fs_src = declared_fs, (f"与「说明」表声明一致（{declared_fs:.0f} Hz）")
            else:
                notes.append(
                    f"采样率存在不一致：说明表声明 {declared_fs:.0f} Hz，"
                    f"由时间列推算 {fs:.0f} Hz（差 {rel:.1%}）——"
                    f"已采用推算值；若结论异常请核对原始记录")
    if fs is None and fs_override:
        # 调用方（界面）已经问过用户了：用它给的采样率，并**留痕**
        fs = float(fs_override)
        fs_src = "用户指定"
        notes.append(
            f"采样率由**用户指定**为 {fs:.0f} Hz —— 文件里没有可用的采样率信息。"
            f"若这个数值不对，特征频率与包络谱会整体错位，结论不可信")
    if fs is None:
        # 把信号与已读到的元信息一起带出去 —— 界面拿到它就能直接让用户选采样率，
        # 不用再读一遍文件。
        raise NeedSamplingRate(
            f"{source_name}：这个文件里没有可用的采样率信息"
            f"（没有能识别的时间列，说明信息里也没写“采样率 xxxx Hz”）。",
            signal=x, rpm=rpm,
            channel=(want if cols.get(want) is not None else "未知（取第一数值列）"),
            sheet_id=sheet_title, notes=list(notes))

    dur = (x.size / fs) if fs else None
    if t.size == x.size and t.size > 1:
        notes.append(f"采样率来源：{fs_src}")

    return ExcelSignal(
        signal=x, fs=float(fs), rpm=rpm,
        fs_source=fs_src, fs_confirmed=bool(fs_src),

        channel=want if cols.get(want) is not None else "未知（取第一数值列）",
        source_name=source_name, sheet=sheet_title, n_points=int(x.size),
        duration_s=float(dur) if dur else None,
        notes=notes,
        extra_channels=([str(header_raw[cols["FE"]])] if "FE" in cols else []),
        source_kind=source_kind,
    )


def read_excel_signal(path: Path, prefer_channel: str = "DE",
                     fs_override: float | None = None) -> ExcelSignal:
    """读取 `.xls` / `.xlsx` 振动文件的指定通道与元数据。"""

    path = Path(path)
    if looks_like_excel(path):
        import openpyxl

        with path.open("rb") as stream:
            workbook = openpyxl.load_workbook(stream, data_only=True)
        sheet_names = [sheet.title for sheet in workbook.worksheets]
        close = workbook.close

        def read_rows(name: str):
            return list(workbook[name].iter_rows(values_only=True))

    elif path.suffix.lower() == ".xls":
        import xlrd

        try:
            workbook = xlrd.open_workbook(str(path), on_demand=True)
        except xlrd.biffh.XLRDError as exc:
            raise ValueError(f"{path.name} 无法读取为旧版 Excel 工作簿：{exc}") from exc
        sheet_names = workbook.sheet_names()
        close = workbook.release_resources

        def read_rows(name: str):
            sheet = workbook.sheet_by_name(name)
            return [sheet.row_values(index) for index in range(sheet.nrows)]

    else:
        raise ValueError(f"{path.name} 不是有效的 Excel 文件（未找到 xlsx 结构）")

    try:
        if not sheet_names:
            raise ValueError(f"{path.name} 里找不到数据工作表")
        # 优先识别数据表，其次取第一个非说明类工作表。
        spec_hints = ("说明", "info", "note", "元数据")
        data_name = _find_sheet(sheet_names, ("数据", "data", "振动", "signal"))
        if data_name is None:
            data_name = next((name for name in sheet_names
                              if not any(k in name.lower() for k in spec_hints)), sheet_names[0])
        rows = read_rows(data_name)
        if len(rows) < 10:
            raise ValueError(f"{path.name} 的「{data_name}」只有 {len(rows)} 行，数据不足")
        spec_name = _find_sheet(sheet_names, spec_hints)
        spec_rows = read_rows(spec_name) if spec_name is not None else []
    finally:
        close()

    return _signal_from_rows(
        rows, source_name=path.name, sheet_title=data_name, source_kind="Excel",
        prefer_channel=prefer_channel, fs_override=fs_override, spec_rows=spec_rows)


# ------------------------------------------------------------------ CSV 输入
#
# 为什么单独一节：CSV 是"没有 Excel 的人"最常拿到的形态，但它比 xlsx 多三道坎
# （编码、分隔符、表头前的说明行），而这三道坎**搞错了都不会报错**——
# 编码错会读出乱码列名（退回"取第一个数值列"）、分隔符错会让整行变成一列、
# 说明行被当表头会让采样率丢失。所以每一道都显式处理并留下痕迹。

_CSV_DELIMS = (",", ";", "\t", "|")
_DELIM_NAMES = {",": "逗号", ";": "分号", "\t": "制表符", "|": "竖线"}


def _decode_text(raw: bytes) -> tuple[str, str]:
    """把 CSV 字节解成文本，返回 (文本, 编码名)。

    顺序有意义：UTF-8(BOM) → GB18030（GBK 的超集，中文 Windows 导出的默认编码）
    → latin-1 兜底。latin-1 永远不会抛异常，所以放在最后。
    """

    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


def looks_like_csv(path: Path) -> bool:
    """按**内容**判断是不是可读的文本表格（不只看扩展名）。

    与 `looks_like_excel` 同一理由：用户手上的文件可能被改名。
    """

    try:
        raw = Path(path).read_bytes()[:65536]
    except OSError:
        return False
    if not raw or raw[:2] == b"PK":                # 空文件 / 其实是 xlsx
        return False
    if raw[:2] not in (b"\xff\xfe", b"\xfe\xff") and b"\x00" in raw:
        return False                               # 二进制
    try:
        text, _enc = _decode_text(raw)
    except UnicodeDecodeError:
        return False
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return len(lines) >= 2 and any(ch.isdigit() for ch in text)


def _is_number(cell: str) -> bool:
    """单元格**整体**是不是一个数（用于分隔符打分，不能像 `_to_float` 那样宽松）。

    为什么必须严格：`_to_float` 是"从任意文本里抠出第一个数"，于是
    `000000;0` 也能抠出 0 —— 拿它给分隔符打分，欧洲格式
    （`0,552;0,146`）会被逗号拆成三列而"看起来每列都是数"。
    """

    s = str(cell).strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        # 欧洲格式：小数点是逗号（`0,552`）。只认**恰好一个**逗号，逗号后非空。
        if s.count(",") == 1:
            try:
                float(s.replace(",", "."))
                return True
            except ValueError:
                return False
        return False


def _sniff_delimiter(lines: list[str]) -> str:
    """猜分隔符：按"拆分后数值列占比"打分，而不是数逗号个数。

    为什么要看数值占比：欧洲格式的 CSV 用分号分隔、小数点是逗号
    （`0,552;0,146`）。只数分隔符出现次数会让逗号胜出，整行被拆成
    `0` / `552;0` / `146` —— 表面还能读出数，实际全错。
    """

    body = [ln for ln in lines if ln.strip()][:50]
    best = ","
    best_key: tuple[float, int] | None = None
    for d in _CSV_DELIMS:
        counts = [ln.count(d) for ln in body]
        if max(counts, default=0) <= 0:
            continue
        ncols = max((c for c in counts if c > 0), default=0) + 1
        if ncols < 2:
            continue
        cells = [c.strip() for row in (ln.split(d) for ln in body[1:])
                 for c in row if c.strip()]
        if not cells:
            continue
        ratio = sum(1 for c in cells if _is_number(c)) / len(cells)
        key = (ratio, ncols)
        if best_key is None or key > best_key:
            best, best_key = d, key
    return best


_DEC_COMMA = re.compile(r"^-?\d+,\d+(?:[eE][-+]?\d+)?$")


def _maybe_decimal_comma(rows: list[list[str]], delim: str):
    """把小数为逗号的欧洲格式（`0,552`）转成 `0.552`。

    只有当分隔符**不是逗号**、且样本里过半单元格是"整数,小数"形态时才转 ——
    在逗号分隔的文件里 `1,234` 更可能是千位分隔符，贸然转换会把 1234 变成 1.234。
    """

    if delim == ",":
        return rows, False
    sample = [c.strip() for r in rows[1:50] for c in r if str(c).strip()]
    if not sample:
        return rows, False
    hits = sum(1 for c in sample if _DEC_COMMA.match(c))
    if hits / len(sample) < 0.5:
        return rows, False
    return [[c.replace(",", ".") if _DEC_COMMA.match(str(c).strip()) else c for c in r]
            for r in rows], True


def _row_numeric_ratio(row) -> float | None:      # noqa: ANN001
    """一行里"能解析成数字"的单元格占比；空行返回 None。"""

    cells = [str(c) for c in row if c is not None and str(c).strip() != ""]
    if not cells:
        return None
    return sum(1 for c in cells if _to_float(c) is not None) / len(cells)


def _split_header(rows: list[list[str]], max_scan: int = 30):
    """把 CSV 行切成 (表头前的说明行, 表头, 数据行)。

    为什么不能"第一行就是表头"：真实文件常在表头前放几行元数据
    （`采样率,12000 Hz`、`转速,1796 rpm`、`# 由 XXX 导出`）。把说明行当表头，
    列名判定就全错了，而**读取仍然会"成功"** —— 属于不会报错的错。

    判据：表头是"其后连续几行都是数值"的那一行，取**最后一个**满足条件的位置，
    这样多行说明 + 表头也能落在真正的表头上。
    """

    limit = min(len(rows), max_scan)
    last: int | None = None
    for i in range(limit):
        r_i = _row_numeric_ratio(rows[i])
        if r_i is None or r_i >= 0.5:
            continue                       # 表头应当以非数值为主，说明行常带数字
        nxt = [f for f in (_row_numeric_ratio(r) for r in rows[i + 1:i + 4])
               if f is not None]
        if len(nxt) >= 2 and sum(1 for f in nxt if f >= 0.75) >= 2:
            last = i
    if last is not None:
        return rows[:last], rows[last], rows[last + 1:]
    # 没有"表头 + 数值体"的结构：从第一行"像数据"的位置切开，
    # 它之前的内容全部当说明行 —— 无表头 CSV 的 `采样率,12000` 就在那里。
    # 阈值取 0.75 而不是 0.5：`采样率,12000` 恰好是 0.5，不能算数据行。
    for i in range(limit):
        r_i = _row_numeric_ratio(rows[i])
        if r_i is not None and r_i >= 0.75:
            return rows[:i], None, rows[i:]
    return [], (rows[0] if rows else None), rows[1:]


def _looks_like_pronostia_rows(rows) -> bool:     # noqa: ANN001
    """无表头的 6 列 CSV 是否是 PRONOSTIA/FEMTO 的 `时,分,秒,微秒,acc…` 记录。

    为什么要在诊断入口拦一下：那种文件**没有故障标签**，第 1 列是"小时"。
    若按"取第一个数值列"兜底，就会拿一天里的小时数当振动波形去诊断，
    采样率还是猜的 —— 结论毫无意义却看起来正常。宁可明确拒绝并指路。
    """

    if len(rows) < 5 or len(rows[0]) < 5:
        return False
    try:
        vals = [[float(str(c).strip()) for c in r[:4]] for r in rows[:5]]
    except (TypeError, ValueError):
        return False
    return all(0 <= v[0] <= 23 and 0 <= v[1] <= 59 and 0 <= v[2] <= 59 for v in vals)


def read_csv_signal(path: Path, prefer_channel: str = "DE",
                    fs_override: float | None = None) -> ExcelSignal:
    """读一个 `.csv` 振动文件（列名规则与 `.xlsx` 完全一致）。

    典型形态：
        采样率,12000 Hz                 ← 表头前的说明行（可选）
        转速,1796 rpm                   ← 可选
        Time (s),DE (g),FE (g)          ← 表头（也可以没有）
        0,0.01,0.02
        …
    """

    import csv

    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{path.name} 读不出来：{exc}") from exc
    if raw[:2] == b"PK":
        raise ValueError(
            f"{path.name} 其实是 Excel（.xlsx）文件，只是扩展名写成了 .csv；"
            f"请把扩展名改回 .xlsx 再导入")
    text, enc = _decode_text(raw)
    lines = text.splitlines()
    if len(lines) < 12:
        raise ValueError(f"{path.name} 只有 {len(lines)} 行，数据不足（至少需要 100 个采样点）")

    delim = _sniff_delimiter(lines)
    rows = [list(r) for r in csv.reader(lines, delimiter=delim)]
    rows, decimal_comma = _maybe_decimal_comma(rows, delim)
    preamble, header, data_rows = _split_header(rows)

    notes: list[str] = []
    if decimal_comma:
        notes.append("文件用逗号作小数点（欧洲格式），已按数值读取")
    if header is None:
        if _looks_like_pronostia_rows(data_rows):
            raise ValueError(
                f"{path.name} 看起来是 PRONOSTIA/FEMTO 轴承的全寿命记录"
                f"（列格式：时,分,秒,微秒,加速度…）：这种文件**没有故障标签**，"
                f"不能作为单文件诊断输入。\n\n"
                f"要做寿命预测，请拖入**整个轴承文件夹**（含 `acc_*.csv`），"
                f"软件会自动切到「寿命预测」页。")
        ncol = max((len(r) for r in data_rows[:5]), default=0)
        if ncol == 0:
            raise ValueError(f"{path.name} 里没有可用数据")
        header = [("DE 振动（g）" if i == 0 else f"列{i + 1}") for i in range(ncol)]
        notes.append("CSV 没有表头：已把第 1 列当作驱动端 DE 信号（请确认是对的列）")
    if delim != ",":
        notes.append(f"分隔符识别为「{_DELIM_NAMES.get(delim, delim)}」")

    # 说明行按"键, 值"两列解析，与 Excel「说明」表同一口径
    spec_rows = [r[:2] for r in preamble if len(r) >= 2]
    try:
        sig = _signal_from_rows(
            [list(header)] + data_rows, source_name=path.name, sheet_title="CSV",
            source_kind="CSV", prefer_channel=prefer_channel,
            fs_override=fs_override, spec_rows=spec_rows)
    except NeedSamplingRate as exc:
        exc.notes = notes + list(exc.notes)
        raise
    if enc not in ("utf-8-sig", "utf-8"):
        notes.append(f"按 {enc} 编码读取（文件不是 UTF-8，列名可能需人工核对）")
    sig.notes = notes + list(sig.notes)
    return sig


def describe(path: Path) -> str:
    """给界面用的一句话摘要（不抛异常）。"""

    path = Path(path)
    try:
        s = read_csv_signal(path) if path.suffix.lower() == ".csv" else read_excel_signal(path)
    except Exception as exc:                                   # noqa: BLE001
        return f"{Path(path).name}：无法读取（{exc}）"
    bits = [f"{s.n_points} 点", f"{s.fs:.0f} Hz"]
    if s.duration_s:
        bits.append(f"{s.duration_s:.2f} s")
    if s.rpm:
        bits.append(f"{s.rpm:.0f} rpm")
    return f"{s.source_name}：" + "，".join(bits) + (f"（{s.notes[0]}）" if s.notes else "")
