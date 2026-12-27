# -*- coding: utf-8 -*-
"""拖放提示文案：实际后缀要写对（`.xlsx` / `.csv` 不能被写成 `.mat`）。"""

from __future__ import annotations

import pytest

onnxruntime = pytest.importorskip("onnxruntime")  # noqa: F841  顺序纪律：ORT 先于 Qt
pytest.importorskip("PyQt5")


def test_xlsx_drop_preview_uses_actual_suffix(tmp_path):
    from bfda.gui.main_window import describe_drop

    f = tmp_path / "vibration.xlsx"
    f.write_bytes(b"not-a-real-xlsx")
    text = describe_drop([f])

    assert ".xlsx" in text
    assert ".mat" not in text
    assert f.name in text


def test_mat_drop_preview_still_works(tmp_path):
    from bfda.gui.main_window import describe_drop

    f = tmp_path / "vibration.mat"
    f.write_bytes(b"not-a-real-mat")
    text = describe_drop([f])

    assert ".mat" in text
    assert f.name in text


def test_csv_drop_preview_uses_actual_suffix(tmp_path):
    """CSV 现在也是诊断输入：预览必须写 `.csv`，不能沿用 `.mat` 的文案。"""

    from bfda.gui.main_window import describe_drop, is_supported_drop

    f = tmp_path / "vibration.csv"
    f.write_text("Time (s),DE (g)\n0,0.1\n", encoding="utf-8")

    assert is_supported_drop(f), ".csv 应被拖放判定接受"
    text = describe_drop([f])
    assert ".csv" in text
    assert ".mat" not in text
    assert f.name in text


def test_pronostia_parent_folder_is_bearing_not_batch_diagnosis(tmp_path):
    """`.csv` 是诊断输入后，拖 PRONOSTIA 父目录不能被展开成上千个 acc 文件。"""

    from bfda.gui.main_window import classify_drop, is_supported_drop

    parent = tmp_path / "Full_Test_set"
    bearing = parent / "Bearing1_3"
    bearing.mkdir(parents=True)
    (bearing / "acc_00001.csv").write_text("8;8;0;425040;0.065;-0.058\n",
                                           encoding="utf-8")

    assert is_supported_drop(parent)
    mats, bearings, others = classify_drop([parent])
    assert not mats and not others
    assert [p.name for p in bearings] == ["Bearing1_3"]
