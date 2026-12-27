from pathlib import Path
from shutil import copyfile

import pytest

from bfda.data.excel_io import NeedSamplingRate, read_excel_signal


FIXTURES = Path(__file__).with_name("fixtures")
WITH_METADATA = FIXTURES / "vibration_metadata.xls"
WITHOUT_METADATA = FIXTURES / "vibration_missing_metadata.xls"


def test_reads_native_xls_workbook():
    signal = read_excel_signal(WITH_METADATA)
    assert (signal.sheet, signal.channel, signal.n_points) == ("数据", "DE", 4096)
    assert (signal.fs, signal.rpm) == (12000, 1750.5)
    with pytest.raises(NeedSamplingRate):
        read_excel_signal(WITHOUT_METADATA)


def test_xls_uses_excel_import_and_diagnosis(tmp_path, monkeypatch, diag):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication, QFileDialog, QInputDialog
    from bfda.gui.main_window import MainWindow, classify_drop, is_supported_drop

    paths = [tmp_path / "with_metadata.XLS", tmp_path / "without_metadata.xls"]
    copyfile(WITH_METADATA, paths[0])
    copyfile(WITHOUT_METADATA, paths[1])
    assert is_supported_drop(paths[0])
    assert classify_drop([tmp_path]) == (paths, [], [])

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._diag = diag
    prompts = []

    def choose_files(_parent, _title, _directory, filters):
        assert "Excel 数据 (*.xls *.xlsx)" in filters
        return [str(paths[0])], ""

    def ask(_parent, title, label, *args, **kwargs):
        assert paths[1].name in label
        prompts.append(title)
        return {"请输入采样率": "24000", "请输入转速": "1757.5"}[title], True

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", choose_files)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    monkeypatch.setattr(QInputDialog, "getText", ask)
    try:
        win.data_page.btn_mat.click()
        assert win.mat_files == [paths[0]]
        assert prompts == []
        assert win.data_page.table.item(0, 4).text().startswith("Excel")

        win.data_page.btn_dir.click()
        assert win.mat_files == paths
        assert prompts == ["请输入采样率", "请输入转速"]
        result = win.diag_page._run(paths[1])
        assert result.input_fs == 24000
        assert result.rpm == 1757.5
        assert result.resampled

        win.handle_dropped_paths([paths[1]], page=win.signal_page)
        x, rpm, _ = win.signal_page._current_signal()
        assert win.mat_files == [paths[1]]
        assert (x.size, rpm) == (2048, 1757.5)
        assert len(win.signal_page.fig.axes) == 3
    finally:
        win.close()
