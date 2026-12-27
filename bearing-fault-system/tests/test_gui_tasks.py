from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from bfda.gui.tasks import diagnose_one, rul_run


class _FakePredictor:
    def __init__(self) -> None:
        self.health = []
        self.conditions = []
        self.estimate_calls = 0
        self.temperatures = []

    def feed_arrays(self, horizontal, vertical, temperature=None, timestamp=None):
        self.health.append(float(len(self.health) + 1))
        self.temperatures.append(temperature)

    @property
    def n_samples(self):
        return len(self.health)

    @property
    def sequence_length(self):
        return 8

    @property
    def last_health_indicator(self):
        return self.health[-1] if self.health else None

    def warning(self):
        return 0.0, "正常"

    def estimate(self, condition=None):
        self.conditions.append(condition)
        self.estimate_calls += 1
        return SimpleNamespace(ok=True, rul_hours=1.5)


def _make_acc_files(tmp_path, count=8):
    folder = tmp_path / "Bearing1_3"
    folder.mkdir()
    for i in range(count):
        (folder / f"acc_{i:05d}.csv").write_text(
            "0,0,0,0,1,2\n", encoding="utf-8")
    return folder


def test_rul_run_passes_condition_and_reports_processed_files(tmp_path):
    folder = _make_acc_files(tmp_path)
    predictor = _FakePredictor()

    result = rul_run(predictor, folder)

    assert predictor.conditions == [1]
    assert result["n_processed"] == 8
    assert result["n_total"] == 8
    assert result["stopped"] is False


def test_rul_run_does_not_estimate_when_only_health_trend_requested(tmp_path):
    folder = _make_acc_files(tmp_path)
    predictor = _FakePredictor()

    result = rul_run(predictor, folder, with_rul=False)

    assert predictor.estimate_calls == 0
    assert result["rul"] == []
    assert result["estimate"] is None


def test_rul_run_reports_processed_count_when_cancelled(tmp_path):
    folder = _make_acc_files(tmp_path, count=10)
    predictor = _FakePredictor()
    checks = 0

    def should_stop():
        nonlocal checks
        checks += 1
        return checks > 3

    result = rul_run(predictor, folder, should_stop=should_stop)

    assert result["stopped"] is True
    assert result["n_processed"] == 3
    assert result["n_total"] == 10


def test_rul_run_reports_default_temperature_usage(tmp_path):
    folder = _make_acc_files(tmp_path, count=2)
    predictor = _FakePredictor()

    result = rul_run(predictor, folder)

    assert result["temperature_default_count"] == 2
    assert result["temperature_source"] == "default"
    assert result["temperature_errors"] == []


def test_rul_run_records_invalid_temperature_file(tmp_path):
    folder = _make_acc_files(tmp_path, count=1)
    (folder / "temp_00001.csv").write_text("not-a-temperature\n", encoding="utf-8")

    result = rul_run(_FakePredictor(), folder)

    assert result["temperature_source"] == "default"
    assert any("temp_00001.csv" in error for error in result["temperature_errors"])


def test_rul_run_reads_each_acc_file_once_and_uses_public_predictor_api(tmp_path, monkeypatch):
    from bfda.data import pronostia

    folder = _make_acc_files(tmp_path, count=8)
    predictor = _FakePredictor()
    calls = []

    def fake_read_acc(path):
        calls.append(path)
        return np.ones(4), np.ones(4) * 2, 12.5

    monkeypatch.setattr(pronostia, "read_acc", fake_read_acc)
    result = rul_run(predictor, folder)

    assert calls == [folder / f"acc_{i:05d}.csv" for i in range(8)]
    assert predictor.last_health_indicator == 8.0
    assert result["hi"] == list(np.arange(1, 9, dtype=float))


def test_rul_task_uses_public_sequence_length_before_inference(tmp_path):
    predictor = _FakePredictor()
    result = rul_run(predictor, _make_acc_files(tmp_path, count=7))
    assert predictor.estimate_calls == 0
    assert len(result["hi"]) == len(result["wz"]) == len(result["rul"]) == 7
    assert np.isnan(result["rul"]).all()


def test_rul_temperature_is_matched_without_reading_acc_twice(tmp_path, monkeypatch):
    from bfda.data import pronostia

    folder = _make_acc_files(tmp_path, count=2)
    (folder / "temp_00001.csv").write_text("0,0,0,0,75\n", encoding="utf-8")
    original = pronostia.read_acc
    reads = []

    def counted_read(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(pronostia, "read_acc", counted_read)
    predictor = _FakePredictor()
    result = rul_run(predictor, folder)
    assert len(reads) == 2
    assert predictor.temperatures == [75.0, 75.0]
    assert result["temperature_default_count"] == 0
    assert result["temperature_source"] == "measured"



def test_diagnose_one_uses_effective_sampling_rate_after_resampling(tmp_path):
    class FakeDiag:
        def __init__(self):
            self.kwargs = None

        def read_mat(self, path):
            return np.zeros(4096, dtype=np.float32), 1796.0, "DE"

        def last_fs_info(self):
            return {
                "fs_declared": 48000.0,
                "fs_source": "说明表",
                "resampled": True,
                "notes": [],
            }

        def last_excel_info(self):
            return SimpleNamespace(fs=48000.0, sheet="数据", channel="DE", notes=[])

        def diagnose_signal(self, *args, **kwargs):
            self.kwargs = kwargs
            return "result"

    diag = FakeDiag()
    assert diagnose_one(diag, tmp_path / "input.xlsx") == "result"
    assert diag.kwargs["fs"] == 12000.0
    assert diag.kwargs["input_fs"] == 48000.0
    assert diag.kwargs["resampled"] is True


def test_diagnose_one_passes_inferred_sampling_rate_for_mat(tmp_path):
    """`.mat` 从目录名推断出 12 kHz 后，必须把有效采样率传给推理层。

    否则 ``check_input`` 会当成“采样率未确认”，把适用结论降级为
    “仅供参考”——这是一个看起来正常、实际误报的静默回归。
    """

    class FakeDiag:
        def __init__(self):
            self.kwargs = None

        def read_mat(self, path):
            return np.zeros(4096, dtype=np.float32), 1796.0, "DE"

        def last_fs_info(self):
            return {
                "fs_declared": 12000.0,
                "fs_effective": 12000.0,
                "fs_source": "目录名",
                "resampled": False,
                "notes": ["上级目录名含 12k，与训练口径一致"],
            }

        def last_excel_info(self):
            return None

        def diagnose_signal(self, *args, **kwargs):
            self.kwargs = kwargs
            return "result"

    diag = FakeDiag()
    assert diagnose_one(diag, tmp_path / "12k Drive End" / "x.mat") == "result"
    assert diag.kwargs["fs"] == 12000.0
    assert diag.kwargs["input_fs"] == 12000.0
    assert diag.kwargs["fs_source"] == "目录名"
    assert diag.kwargs["resampled"] is False
    assert diag.kwargs["file_kind"] == "CWRU .mat（驱动端）"
