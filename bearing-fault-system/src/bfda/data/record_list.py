"""读取桌面那份「CRWU_精选30条记录清单.xlsx」，并缓存成 CSV。

用标准库解析 xlsx（zipfile + ElementTree），不引第三方依赖，保证数据管线可复现、
不靠手抄数字。列的位置从**表头行**动态解析，不写死列字母。
"""

from __future__ import annotations

import os

import csv
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from ..config import PROCESSED_DIR

# 审查 #4：不写死某台机器的桌面路径，改成环境变量 / 项目内约定位置
XLSX_DEFAULT = Path(
    os.environ.get("BFDA_RECORD_LIST")
    or (Path(__file__).resolve().parents[3] / "data" / "CRWU_精选30条记录清单.xlsx"))
CSV_CACHE = PROCESSED_DIR / "record_list.csv"

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_COL_RE = re.compile(r"^[A-Z]+")


@dataclass(frozen=True)
class RecordEntry:
    index: int
    label: str
    code: str
    state: str
    fault_type: str
    size_inch: float
    load_hp: int
    rpm: float | None
    n_points: int
    n_samples: int
    split: str


def _cell_col(ref: str) -> str:
    return _COL_RE.match(ref).group()


def _read_xlsx(path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.iter(f"{_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))

        sheet_name = next(n for n in z.namelist()
                          if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        root = ET.fromstring(z.read(sheet_name))
        rows: list[dict[str, str]] = []
        for row in root.iter(f"{_NS}row"):
            cells: dict[str, str] = {}
            for c in row.findall(f"{_NS}c"):
                ref = c.get("r") or ""
                if not ref:
                    continue
                v = c.find(f"{_NS}v")
                val = v.text if v is not None else ""
                if c.get("t") == "s" and val != "":
                    val = shared[int(val)]
                cells[_cell_col(ref)] = val
            rows.append(cells)
        return rows


def _to_float(v: str | None) -> float | None:
    if v in (None, "", "-"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _to_int(v: str | None, default: int = 0) -> int:
    f = _to_float(v)
    return default if f is None else int(f)


def load_record_list(xlsx: Path | None = None, use_cache: bool = True) -> list[RecordEntry]:
    """返回 30 条记录清单。优先读 CSV 缓存，缺失或过期时从 xlsx 解析并写缓存。"""

    src = xlsx or XLSX_DEFAULT

    if use_cache and CSV_CACHE.exists() and (not src.exists() or CSV_CACHE.stat().st_mtime >= src.stat().st_mtime):
        return _read_csv(CSV_CACHE)

    if not src.exists():
        raise FileNotFoundError(f"清单不存在：{src}")

    raw = _read_xlsx(src)
    if not raw:
        raise ValueError(f"清单为空：{src}")
    header = raw[0]
    col_by_name = {name: col for col, name in header.items()}

    def col(name: str, fallback: str) -> str:
        return col_by_name.get(name, fallback)

    entries: list[RecordEntry] = []
    for row in raw[1:]:
        label = row.get(col("记录标签", "B"), "").strip()
        if not label:
            continue
        entries.append(RecordEntry(
            index=_to_int(row.get(col("序号", "A"))),
            label=label,
            code=row.get(col("记录编号", "C"), "").strip(),
            state=row.get(col("状态", "D"), "").strip(),
            fault_type=row.get(col("故障类型", "E"), "").strip(),
            size_inch=_to_float(row.get(col("故障尺寸(英寸)", "F"))) or 0.0,
            load_hp=_to_int(row.get(col("载荷(HP)", "H"))),
            rpm=_to_float(row.get(col("转速(RPM)", "I"))),
            n_points=_to_int(row.get(col("点数", "K"))),
            n_samples=_to_int(row.get(col("4096点样本数", "M"))),
            split=row.get(col("用途", "N"), "").strip(),
        ))

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_CACHE.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(RecordEntry.__dataclass_fields__))
        w.writeheader()
        for e in entries:
            w.writerow(e.__dict__)
    return entries


def _read_csv(path: Path) -> list[RecordEntry]:
    out: list[RecordEntry] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            out.append(RecordEntry(
                index=int(row["index"]), label=row["label"], code=row["code"],
                state=row["state"], fault_type=row["fault_type"],
                size_inch=float(row["size_inch"]), load_hp=int(row["load_hp"]),
                rpm=(float(row["rpm"]) if row["rpm"] not in ("", "None") else None),
                n_points=int(row["n_points"]), n_samples=int(row["n_samples"]),
                split=row["split"],
            ))
    return out


def summarize(entries: list[RecordEntry]) -> str:
    by_state: dict[str, int] = {}
    n_total = n_train = n_test = 0
    for e in entries:
        by_state[e.state] = by_state.get(e.state, 0) + 1
        n_total += e.n_samples
        if e.split == "train":
            n_train += e.n_samples
        elif e.split == "test":
            n_test += e.n_samples
    parts = [f"记录 {len(entries)} 条", f"样本合计 {n_total}", f"train {n_train}", f"test {n_test}"]
    parts += [f"{k} {v} 条" for k, v in sorted(by_state.items())]
    return " | ".join(parts)
