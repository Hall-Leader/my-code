from __future__ import annotations

import numpy as np
import pytest

from bfda_models import rul_interval_calibration as calibration
from bfda.rul_predictor import RULPredictor


def _calibrate():
    return calibration.calibrate_intervals(
        predictions=np.full(8, 10.0), truths=np.full(8, 12.0),
        life_fractions=np.tile([0.2, 0.8], 4),
        groups=np.repeat(["b1", "b2", "b3", "b4"], 2), target_coverage=0.8,
    )


def test_calibration_alone_cannot_claim_validation_and_sparse_segments_use_global_band():
    result = _calibrate()
    assert result["status"] == "calibrated"
    assert result["n_groups"] == 4
    assert result["target_coverage"] == 0.8
    assert all(item["offset_low_h"] == -2.0 for item in result["segments"])
    assert all(item["offset_high_h"] == 2.0 for item in result["segments"])
    assert result["segments"][2]["source"] == "pooled_bearings"


def test_correlated_rows_do_not_count_as_independent_bearings():
    result = calibration.calibrate_intervals(
        np.full(100, 10.0), np.full(100, 12.0), np.full(100, 0.2),
        np.repeat(["b1", "b2"], 50), target_coverage=0.8,
    )
    assert result["status"] == "unavailable"


@pytest.mark.parametrize("coverage", [0.0, 1.0, float("nan")])
def test_invalid_coverage_is_rejected_even_without_samples(coverage):
    with pytest.raises(ValueError, match="coverage"):
        calibration.calibrate_intervals([], [], [], [], target_coverage=coverage)


def test_validation_uses_disjoint_groups_and_reports_true_life_segments():
    result = calibration.validate_intervals(
        _calibrate(), predictions=np.full(6, 10.0), truths=np.full(6, 11.0),
        life_fractions=np.tile([0.2, 0.8, 0.95], 2),
        selection_fractions=np.full(6, 0.2), groups=np.repeat(["v1", "v2"], 3),
    )
    assert result["status"] == "validated"
    assert result["validation"]["coverage"] == 1.0
    assert result["validation"]["n_groups"] == 2
    assert all(s["coverage"] == 1.0 for s in result["validation"]["segments"])
    with pytest.raises(ValueError, match="overlap"):
        calibration.validate_intervals(_calibrate(), [10.0], [11.0], [0.2], ["b1"], [0.2])


def test_validation_failure_is_not_enabled_for_runtime():
    result = calibration.validate_intervals(
        _calibrate(), np.full(6, 10.0), np.full(6, 100.0),
        np.tile([0.2, 0.8, 0.95], 2), np.repeat(["v1", "v2"], 3),
        selection_fractions=np.full(6, 0.2),
    )
    assert result["status"] == "validation_failed"
    assert result["validation"]["coverage"] == 0.0


def _predictor(meta=None):
    class Model:
        def rul(self, arr):
            return np.array([0.5], dtype=np.float32)

    p = RULPredictor(Model(), {
        "norm": {"mean": [0.0] * 7, "std": [1.0] * 7}, "seq_len": 1,
        **(meta or {}),
    })
    p.feed_features(np.zeros(7), rms_raw=1.0)
    return p


def test_unvalidated_interval_is_missing_instead_of_zero_width():
    est = _predictor({"intervals": [{"q10_h": -1, "q90_h": 1}] * 3}).estimate(1)
    assert est.ok
    assert est.rul_hours_low is None and est.rul_hours_high is None
    assert est.interval_text == "校准区间不可用"
    assert all("?" not in note for note in est.notes)


def test_validated_interval_is_used_and_formatted_for_all_consumers():
    p = _predictor({"interval_calibration": {
        "status": "validated", "target_coverage": 0.8,
        "segments": [{"offset_low_h": -1.0, "offset_high_h": 2.0}] * 3,
    }})
    est = p.estimate(1)
    assert est.rul_hours_low == pytest.approx(est.rul_hours - 1.0)
    assert est.rul_hours_high == pytest.approx(est.rul_hours + 2.0)
    assert "校准预测区间" in est.interval_text


def test_export_meta_preserves_calibration_only_for_same_checkpoint(tmp_path):
    from bfda_models.export_onnx_multitask import calibration_for_export

    checkpoint = tmp_path / "rul_lstm.pt"
    checkpoint.write_bytes(b"model")
    existing = {
        "source_ckpt": "rul_lstm.pt",
        "source_ckpt_mtime": checkpoint.stat().st_mtime,
        "source_ckpt_size": checkpoint.stat().st_size,
        "interval_calibration": {"status": "validated"},
    }
    assert calibration_for_export(existing, checkpoint)["status"] == "validated"
    checkpoint.write_bytes(b"new-model")
    assert calibration_for_export(existing, checkpoint)["status"] == "unavailable"
