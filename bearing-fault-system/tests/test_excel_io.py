# -*- coding: utf-8 -*-
"""Excel 读取的边界：列名识别、采样率来源、缺信息时的处理。

这些点每一个都曾经被抓出来过 bug（Index 列被当通道、T(s) 认不出、
只有 RPM 被当信号、缺采样率直接报错）。
"""

import numpy as np
import openpyxl
import pytest

from bfda.data.excel_io import (
    NeedSamplingRate,
    _channel_of,
    _is_meta,
    _is_time,
    read_excel_signal,
)


def _mk(tmp_path, name, sheets):
    f = tmp_path / f"{name}.xlsx"
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for title, rows in sheets:
        ws = wb.create_sheet(title)
        for r in rows:
            ws.append(r)
    wb.save(f)
    return f


@pytest.mark.parametrize("name,want", [
    ("DE", "DE"), ("DE 振动（g）", "DE"), ("驱动端", "DE"),
    ("FE", "FE"), ("风扇端", "FE"),
    ("Index", None), ("Order", None), ("Reference", None), ("RPM", None),
])
def test_channel_detection(name, want):
    assert _channel_of(name) == want


def test_meta_columns_are_not_signals():
    assert _is_meta("RPM") and _is_meta("采样率")
    assert not _is_meta("DE 振动（g）")


@pytest.mark.parametrize("name", ["T (s)", "t（s）", "时间（s）", "Time (s)"])
def test_time_column_recognised(name):
    assert _is_time(name)


def test_index_column_before_de_is_not_taken_as_signal(tmp_path):
    n = 600
    de = np.linspace(-0.5, 0.5, n)
    f = _mk(tmp_path, "idx", [
        ("数据", [["Index", "DE 振动（g）", "时间（s）"]]
         + [[i + 1, float(de[i]), i / 12000.0] for i in range(n)]),
        ("说明", [["驱动端振动 DE_time（g）", "采样率 12000 Hz"]]),
    ])
    s = read_excel_signal(f)
    assert np.allclose(s.signal[:6], de[:6], atol=1e-5)


def test_missing_fs_raises_dedicated_exception(tmp_path):
    f = _mk(tmp_path, "nofs", [
        ("数据", [["DE (g）"]] + [[0.1] for _ in range(600)]),
        ("说明", [["设备", "CWRU"]]),
    ])
    with pytest.raises(NeedSamplingRate) as ei:
        read_excel_signal(f)
    assert len(ei.value.signal) == 600, "异常里要带着已解析好的信号"


def test_fs_override_works_and_is_recorded(tmp_path):
    f = _mk(tmp_path, "ovr", [
        ("数据", [["DE (g）"]] + [[0.1] for _ in range(600)]),
    ])
    s = read_excel_signal(f, fs_override=12000.0)
    assert s.fs == pytest.approx(12000.0)
    assert any("用户指定" in n for n in s.notes)


def test_rpm_only_file_is_refused(tmp_path):
    f = _mk(tmp_path, "rpm", [
        ("数据", [["时间（s）", "RPM"]] + [[i / 12000.0, 1796.0] for i in range(300)]),
    ])
    with pytest.raises(ValueError):
        read_excel_signal(f)
