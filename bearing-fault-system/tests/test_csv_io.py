# -*- coding: utf-8 -*-
"""CSV 读取的边界：编码、分隔符、表头前说明行、PRONOSTIA 误判拦截。

为什么要单测这些：CSV 的失败方式几乎都是"读得出数、但结论基于错的数据"——
编码错会把列名读成乱码（退回第一个数值列）、分隔符错会把整行挤成一列、
说明行被当表头会让采样率整个丢失。每一种都不报错。
"""

from __future__ import annotations

import numpy as np
import pytest

from bfda.data.excel_io import NeedSamplingRate, read_csv_signal

FS = 12_000.0
N = 2_000


def _write(path, headers, *, fs: float = FS, n: int = N, delim: str = ",",
           dec_comma: bool = False, preamble=(), encoding: str = "utf-8",
           with_header: bool = True):
    """造一个振动 CSV。`headers[0]` 是时间列时写时间戳，否则写波形。"""

    t = np.arange(n) / fs
    de = 0.1 * np.sin(2 * np.pi * 100 * t)
    fe = 0.2 * np.cos(2 * np.pi * 50 * t)

    def fmt(v: float) -> str:
        text = f"{v:.9g}"
        return text.replace(".", ",") if dec_comma else text

    lines = [delim.join(row) for row in preamble]
    if with_header:
        lines.append(delim.join(headers))
    for i in range(n):
        cells = []
        for j, h in enumerate(headers):
            if j == 0 and ("时间" in h or "time" in h.lower()):
                cells.append(fmt(float(t[i])))
            elif "FE" in h or "风扇" in h:
                cells.append(fmt(float(fe[i])))
            else:
                cells.append(fmt(float(de[i])))
        lines.append(delim.join(cells))
    with path.open("w", encoding=encoding, newline="") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def test_time_column_gives_fs_and_picks_de_not_fe(tmp_path):
    f = _write(tmp_path / "v.csv", ["时间（s）", "DE 振动（g）", "FE 振动（g）"])
    s = read_csv_signal(f)

    assert abs(s.fs - FS) < 1
    assert s.channel == "DE"
    assert s.source_kind == "CSV" and "CSV" in s.kind_label
    # DE 是 0.1·sin（RMS≈0.0707），FE 是 0.2·cos（RMS≈0.1414）：用幅值区分取错列
    assert abs(float(np.sqrt((s.signal ** 2).mean())) - 0.0707) < 0.01
    assert any("忽略 FE" in n for n in s.notes)


def test_preamble_provides_fs_and_rpm_without_time_column(tmp_path):
    f = _write(tmp_path / "p.csv", ["DE 振动（g）"],
               preamble=[["采样率", "12000 Hz"], ["转速", "1796 rpm"]])
    s = read_csv_signal(f)

    assert abs(s.fs - FS) < 1
    assert s.rpm == 1796
    assert "说明行" in s.fs_source


def test_preamble_fs_without_unit_is_accepted(tmp_path):
    """`采样率,12000`（不带 Hz）是极常见的写法，不能判成"无采样率"。"""

    f = _write(tmp_path / "bare.csv", ["DE 振动（g）"], preamble=[["采样率", "12000"]])
    assert abs(read_csv_signal(f).fs - FS) < 1


def test_semicolon_delimiter_with_decimal_comma(tmp_path):
    """欧洲格式：分号分隔 + 逗号小数点。按逗号拆会把 `0,552` 拆成两列。"""

    f = _write(tmp_path / "eu.csv", ["时间（s）", "DE 振动（g）"],
               delim=";", dec_comma=True)
    s = read_csv_signal(f)

    assert abs(s.fs - FS) < 1
    assert abs(float(np.sqrt((s.signal ** 2).mean())) - 0.0707) < 0.01


def test_tab_delimited(tmp_path):
    f = _write(tmp_path / "t.tsv", ["Time (s)", "DE (g)"], delim="\t")
    s = read_csv_signal(f)

    assert abs(s.fs - FS) < 1
    assert s.channel == "DE"


def test_gbk_encoded_chinese_headers(tmp_path):
    """中文 Windows 导出的 CSV 常是 GBK；读成乱码会认不出列名。"""

    f = _write(tmp_path / "gbk.csv", ["时间（s）", "DE 振动（g）"], encoding="gbk")
    s = read_csv_signal(f)

    assert abs(s.fs - FS) < 1
    assert s.channel == "DE"


def test_headerless_single_column(tmp_path):
    """只有一列数字、表头前写采样率 —— 常见的手工导出形态。"""

    f = tmp_path / "no_header.csv"
    de = 0.1 * np.sin(2 * np.pi * 100 * np.arange(N) / FS)
    lines = ["采样率,12000"] + [f"{v:.9g}" for v in de]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")

    s = read_csv_signal(f)
    assert abs(s.fs - FS) < 1
    assert s.n_points == N
    assert any("没有表头" in n for n in s.notes)


def test_missing_fs_raises_need_sampling_rate_and_override_works(tmp_path):
    f = _write(tmp_path / "nofs.csv", ["DE 振动（g）"])
    with pytest.raises(NeedSamplingRate):
        read_csv_signal(f)
    # 界面拿到异常后问用户，再用用户给的采样率继续
    s = read_csv_signal(f, fs_override=FS)
    assert abs(s.fs - FS) < 1
    assert "用户指定" in s.fs_source


def test_csv_that_is_really_xlsx_is_rejected_with_actionable_message(tmp_path):
    f = tmp_path / "fake.csv"
    f.write_bytes(b"PK\x03\x04not-a-real-zip")
    with pytest.raises(ValueError, match="xlsx"):
        read_csv_signal(f)


def test_single_pronostia_acc_file_is_rejected(tmp_path):
    """单文件没有故障标签，第 1 列是"小时"；按兜底取首个数值列会拿时间当波形。"""

    f = tmp_path / "acc_00001.csv"
    f.write_text("\n".join("9;39;39;65664;0.552;-0.146" for _ in range(2_560)) + "\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="文件夹"):
        read_csv_signal(f)


def test_csv_and_xlsx_parse_to_the_same_signal(tmp_path):
    """同一份记录导出成 CSV 与 xlsx，必须读出同一条信号（共用解析链的自证）。"""

    openpyxl = pytest.importorskip("openpyxl")

    n = N
    fs = FS
    t = np.arange(n) / fs
    de = 0.1 * np.sin(2 * np.pi * 100 * t)
    headers = ["时间（s）", "DE 振动（g）"]

    csv_path = _write(tmp_path / "same.csv", headers)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "数据"
    ws.append(headers)
    for i in range(n):
        ws.append([float(t[i]), float(de[i])])
    xlsx_path = tmp_path / "same.xlsx"
    wb.save(xlsx_path)

    from bfda.data.excel_io import read_excel_signal

    a = read_csv_signal(csv_path)
    b = read_excel_signal(xlsx_path)

    # CSV 里的时间是文本（9 位有效数字），末位舍入会让 fs 差 ~2e-5 Hz；
    # 口径一致看的是"同一套判定链"，不是浮点逐位相同。
    assert a.fs == pytest.approx(b.fs, rel=1e-6)
    assert a.channel == b.channel
    assert a.n_points == b.n_points
    assert np.allclose(a.signal, b.signal, atol=1e-6)
