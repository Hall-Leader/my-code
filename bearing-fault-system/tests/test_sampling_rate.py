# -*- coding: utf-8 -*-
"""采样率溯源与适用范围（审查 #1）。

核心断言：**"没确认"不等于"等于 12 kHz"**。
"""

import numpy as np
import pytest

from bfda.config import WINDOW


def _sig(n=WINDOW * 3):
    return np.zeros(n, dtype=np.float32)


def test_unknown_fs_is_not_reported_as_applicable(diag):
    r = diag.diagnose_signal(_sig(), 1796.0, source="x.mat", fs=None)
    app = str(r.verdict.get("applicability"))
    assert "未确认" in app
    assert not app.startswith("适用"), f"采样率未知却报适用：{app}"


def test_unknown_fs_raises_warning(diag):
    r = diag.diagnose_signal(_sig(), 1796.0, source="x.mat", fs=None)
    assert any("采样率未确认" in w for w in r.warnings)


def test_unknown_fs_distinguishes_input_and_effective(diag):
    r = diag.diagnose_signal(_sig(), 1796.0, source="x.mat", fs=None)
    assert r.input_fs is None
    assert r.fs == pytest.approx(12000.0)


def test_confirmed_fs_still_applicable(diag):
    r = diag.diagnose_signal(_sig(), 1796.0, source="x.mat",
                             fs=12000.0, fs_source="说明表")
    assert str(r.verdict.get("applicability")).startswith("适用")


def test_wrong_fs_degrades(diag):
    r = diag.diagnose_signal(_sig(), 1796.0, source="x.mat",
                             fs=48000.0, fs_source="说明表")
    assert "仅供参考" in str(r.verdict.get("applicability"))


@pytest.mark.parametrize("d,want", [
    ("25.6kHz", 25600.0), ("12.8 kHz", 12800.0), ("fs_25.6k", 25600.0),
    ("48k", 48000.0), ("12k", 12000.0), ("48000hz", 48000.0),
])
def test_fs_from_path_decimals(d, want):
    from bfda.data.cwru48k import fs_from_path

    assert fs_from_path(f"C:/x/{d}/a.mat") == pytest.approx(want)


def test_diagnose_files_passes_inferred_fs_for_mat(tmp_path):
    """另一条批量路径（diagnose_files）也不能丢掉 `.mat` 的推断采样率。"""

    from bfda.inference import DiagnosisResult, Diagnostician

    class FakeDiag(Diagnostician):
        def __init__(self):
            self.kwargs = None

        def read_mat(self, path):
            return _sig(WINDOW * 2), 1796.0, "DE"

        def last_fs_info(self):
            return {
                "fs_declared": 12000.0,
                "fs_effective": 12000.0,
                "fs_source": "目录名",
                "resampled": False,
            }

        def last_excel_info(self):
            return None

        def diagnose_signal(self, *args, **kwargs):
            self.kwargs = kwargs
            return DiagnosisResult(
                source="x.mat", file_kind=kwargs.get("file_kind", ""),
                n_samples=WINDOW * 2, n_windows=2,
                fs=kwargs.get("fs") or 12000.0, rpm=1796.0, load_hp=0)

    diag = FakeDiag()
    results = diag.diagnose_files([tmp_path / "12k Drive End" / "x.mat"])

    assert diag.kwargs["fs"] == pytest.approx(12000.0)
    assert diag.kwargs["input_fs"] == pytest.approx(12000.0)
    assert diag.kwargs["fs_source"] == "目录名"
    assert diag.kwargs["resampled"] is False
    assert results[0].file_kind == "CWRU .mat（驱动端）"
