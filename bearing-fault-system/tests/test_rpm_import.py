from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from bfda.data.excel_io import read_csv_signal, read_excel_signal


def _csv(path, *, rpm_column=False, sampling_rate=True):
    header = "DE (g),RPM" if rpm_column else "DE (g)"
    values = [f"{value},1782.5" if rpm_column else str(value)
              for value in np.sin(np.arange(4096) * 0.1)]
    lines = (["Sampling rate,12000 Hz"] if sampling_rate else []) + [header] + values
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


@pytest.mark.parametrize("file_type", ["csv", "xlsx"])
def test_reads_rpm_from_data_column(tmp_path, file_type):
    if file_type == "csv":
        signal = read_csv_signal(_csv(tmp_path / "input.csv", rpm_column=True))
    else:
        from openpyxl import Workbook

        workbook = Workbook()
        sheet = workbook.active
        sheet.append(["Time (s)", "DE (g)", "转速 (rpm)"])
        for i in range(120):
            sheet.append([i / 12000, i / 120, 1782.5])
        path = tmp_path / "input.xlsx"
        workbook.save(path)
        signal = read_excel_signal(path)
    assert signal.rpm == 1782.5


def test_import_requests_missing_rpm_and_uses_it_for_diagnosis(tmp_path, monkeypatch, diag):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication, QFileDialog, QInputDialog
    from bfda.gui.main_window import MainWindow
    from bfda.gui import worker

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._diag = diag
    no_rpm = _csv(tmp_path / "no_rpm.csv")
    with_rpm = _csv(tmp_path / "with_rpm.csv", rpm_column=True)
    no_fs = _csv(tmp_path / "no_fs.csv", sampling_rate=False)
    cancelled = tmp_path / "cancelled.mat"
    savemat(cancelled, {"X001_DE_time": np.ones(4096), "RPM": np.empty(0), "Fs": 12000.0})
    prompts = []
    answers = iter([("0", True), ("1750.5", True), ("", False),
                    ("24000", True), ("1719", True)])

    def ask(_parent, title, label, *args, **kwargs):
        prompts.append((title, label))
        return next(answers)

    monkeypatch.setattr(QInputDialog, "getText", ask)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        lambda *args: ([str(no_rpm), str(with_rpm), str(cancelled)], ""))
    monkeypatch.setattr(worker, "FORCE_SYNC", True)
    try:
        win.data_page.btn_mat.click()
        assert len(prompts) == 3
        assert all(title == "请输入转速" for title, _ in prompts)
        assert all(no_rpm.name in label for _, label in prompts[:2])
        assert cancelled.name in prompts[2][1]
        assert win.mat_files == [no_rpm, with_rpm]
        assert win.data_page.table.item(0, 2).text() == "1750.5"
        assert win.data_page.table.item(1, 2).text() == "1782.5"
        assert win.signal_page._current_signal()[1] == 1750.5
        assert win.diag_page._run(no_rpm).rpm == 1750.5

        win.handle_dropped_paths([no_fs], page=win.data_page)
        assert [title for title, _ in prompts[-2:]] == ["请输入采样率", "请输入转速"]
        assert all(no_fs.name in label for _, label in prompts[-2:])
        assert win.data_page.table.item(0, 2).text() == "1719"
        assert win.signal_page._current_signal()[0].size == 2048
        win.diag_page.diagnose_current()
        assert win.last_results[0].rpm == 1719
        assert win.last_results[0].input_fs == 24000

        win.handle_dropped_paths([with_rpm], page=win.signal_page)
        assert len(prompts) == 5
        assert win.signal_page._current_signal()[1] == 1782.5
        assert len(win.signal_page.fig.axes) == 3
    finally:
        win.close()



@pytest.mark.parametrize("file_type", ["csv", "xlsx", "mat"])
def test_import_asks_for_missing_sampling_rate_per_file(tmp_path, monkeypatch, diag, file_type):
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication, QInputDialog
    from bfda.gui.main_window import MainWindow
    from bfda.gui import worker

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win._diag = diag
    paths = [tmp_path / f"{name}.{file_type}" for name in ("first", "second", "cancel", "known")]
    signal = np.sin(np.arange(8192) * 0.1)
    for path in paths:
        known = path.stem == "known"
        if file_type == "mat":
            values = {"X001_DE_time": signal, "X001RPM": 1750}
            if known:
                values["Fs"] = 12000
            savemat(path, values)
        elif file_type == "csv":
            _csv(path, rpm_column=True, sampling_rate=known)
        else:
            from openpyxl import Workbook

            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["DE (g)", "RPM"])
            for value in signal:
                sheet.append([float(value), 1750])
            if known:
                workbook.create_sheet("说明").append(["采样率", 12000])
            workbook.save(path)

    prompts = []
    answers = iter([("nan", True), ("24000", True), ("12000", True), ("", False)])

    def ask(_parent, title, label, *args, **kwargs):
        assert "采样率" in title
        prompts.append(label)
        return next(answers)

    monkeypatch.setattr(QInputDialog, "getText", ask)
    monkeypatch.setattr(worker, "FORCE_SYNC", True)
    try:
        assert win.data_page.show_imported(paths) == 3
        assert all(p.name in label for p, label in zip([paths[0], *paths[:3]], prompts))
        assert len(prompts) == 4
        assert win.mat_files == [paths[0], paths[1], paths[3]]
        first = win.signal_page._current_signal()[0]
        assert first.size == (4096 if file_type == "csv" else 8192) // 2
        assert win.diag_page._run(paths[0]).input_fs == 24000
        win.diag_page.diagnose_all()
        assert [r.input_fs for r in win.last_results] == [24000, 12000, 12000]
        assert win.last_results[0].resampled
        assert "用户指定" in win.last_results[0].fs_source
        assert len(prompts) == 4
    finally:
        win.close()
