# -*- coding: utf-8 -*-
"""寿命预测：温度不继承、区间方向、元数据一致性。"""

import pytest
import numpy as np

from bfda.rul_predictor import RULPredictor


@pytest.fixture(scope="module")
def acc_files():
    pytest.importorskip("onnxruntime")
    from bfda.config import PRONOSTIA_LEARNING
    from bfda.data.pronostia import iter_runs

    run = next(iter_runs(PRONOSTIA_LEARNING))
    return sorted(run.acc_files)


def test_temperature_not_inherited_between_files(acc_files):
    """审查 #3：不给温度时必须回落到训练集中位数，不能用上一条的。"""

    p = RULPredictor.load()
    p.feed_file(acc_files[0], temperature=75.0)
    assert p._last_temp == pytest.approx(75.0)
    p.feed_file(acc_files[1])                       # 不给温度
    assert p._last_temp == pytest.approx(float(p._temp_default))
    assert p._last_temp_source == "default"


def test_temperature_source_traceable(acc_files):
    p = RULPredictor.load()
    p.feed_file(acc_files[0], temperature=90.0)
    assert p._last_temp_source == "measured"


def test_interval_contains_point_prediction(acc_files):
    p = RULPredictor.load()
    for f in acc_files[:70]:
        p.feed_file(f)
    e = p.estimate(condition=1)
    if not e.ok:
        pytest.skip("样本不足")
    if e.rul_hours_low is None:
        assert e.rul_hours_high is None
        assert "不可用" in e.interval_text
    else:
        assert 0.0 <= e.rul_hours_low <= e.rul_hours_high


def test_meta_has_expected_error_band():
    import json

    from bfda.config import MODELS_DIR

    m = json.loads((MODELS_DIR / "rul_onnx_meta.json").read_text(encoding="utf-8"))
    assert m.get("temp_default") is not None
    band = m.get("expected_error_h") or []
    assert any(x.get("segment") == "整体" for x in band), "要有整体误差带"
    assert m.get("source_ckpt_mtime") is not None, "要有源 checkpoint 指纹（防重训忘导出）"


def test_array_and_file_input_have_identical_features_and_health(acc_files):
    from bfda.data.pronostia import read_acc

    by_file, by_array = RULPredictor.load(), RULPredictor.load()
    horizontal, vertical, timestamp = read_acc(acc_files[0])
    by_file.feed_file(acc_files[0], temperature=75.0)
    assert by_array.last_health_indicator is None
    by_array.feed_arrays(horizontal, vertical, temperature=75.0, timestamp=timestamp)
    assert by_array.n_samples == by_file.n_samples == 1
    assert by_array.sequence_length == 64
    assert by_array.last_health_indicator == pytest.approx(by_file.last_health_indicator)
    np.testing.assert_array_equal(by_array._feats, by_file._feats)


def test_array_input_rejects_truncated_or_nonfinite_measurements():
    p = RULPredictor(None, {"mean": [0] * 7, "std": [1] * 7})
    with pytest.raises(ValueError, match="2560"):
        p.feed_arrays(np.ones(10), np.ones(10))
    with pytest.raises(ValueError, match="finite"):
        p.feed_arrays(np.full(2560, np.nan), np.ones(2560))
    assert p.n_samples == 0
