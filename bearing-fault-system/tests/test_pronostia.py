from pathlib import Path

import pytest

from bfda.data.pronostia import BearingRun, load_signal_series


def test_load_signal_series_rejects_truncated_sample(tmp_path):
    path = tmp_path / "acc_00001.csv"
    rows = [f"0,0,0,0,{i},-{i}\n" for i in range(10)]
    path.write_text("".join(rows), encoding="utf-8")
    run = BearingRun("Bearing1_1", 1, 1, tmp_path, (path,), ())

    with pytest.raises(ValueError, match="sample length mismatch"):
        load_signal_series(run)
