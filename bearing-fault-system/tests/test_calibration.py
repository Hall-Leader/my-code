# -*- coding: utf-8 -*-
"""概率校准的边界：不改变结论、缺失文件可退化、拟合要有实际收益。"""

from __future__ import annotations

import numpy as np
import pytest

from bfda.calibration import (
    ece,
    fit_temperature_logits,
    fit_temperature_probs,
    load_calibration,
    nll_logits,
    softmax_logits,
    temper_probs,
)


def test_softmax_normalized_and_temperature_softens():
    logits = np.array([[4.0, 1.0, 0.0, 0.0]])
    p1 = softmax_logits(logits, 1.0)
    p3 = softmax_logits(logits, 3.0)
    assert p1.sum() == pytest.approx(1.0)
    assert p3.max() < p1.max()          # 温度升高 → 分布变平
    # 温度不改变 argmax
    assert p1.argmax() == p3.argmax() == 0


def test_temper_probs_is_equivalent_to_logit_temperature():
    p = np.array([[0.6, 0.2, 0.1, 0.1]])
    z = np.log(p)                        # 还原 logits（差一个常数不影响 softmax）
    a = temper_probs(p, 0.5)
    b = softmax_logits(z, 0.5)
    assert np.allclose(a, b, atol=1e-9)


def test_fit_temperature_recovers_overconfidence():
    # 85% 正确、但 logits 一直很自信（p≈0.95）→ 最优温度应 > 1（把分布压平）
    rng = np.random.default_rng(0)
    n = 400
    logits = np.tile(np.array([3.0, 0.0, 0.0, 0.0]), (n, 1))
    labels = np.zeros(n, dtype=int)
    wrong = rng.choice(n, size=int(n * 0.15), replace=False)
    labels[wrong] = 1                    # 但这 15% 实际是别的类

    t = fit_temperature_logits(logits, labels)
    assert t > 1.0, f"应压平过度自信的分布，实得 T={t}"
    assert nll_logits(logits, labels, t) < nll_logits(logits, labels, 1.0)


def test_fit_temperature_clamped_to_bounds():
    logits = np.tile(np.array([2.0, 0.0, 0.0, 0.0]), (100, 1))
    labels = np.zeros(100, dtype=int)
    t = fit_temperature_logits(logits, labels, bounds=(0.5, 2.0))
    assert 0.5 <= t <= 2.0


def test_ece_detects_miscalibration_and_improves():
    logits = np.tile(np.array([3.0, 0.0, 0.0, 0.0]), (400, 1))
    labels = np.zeros(400, dtype=int)
    labels[:60] = 1
    p0 = softmax_logits(logits, 1.0)
    e0, table = ece(p0, labels)
    t = fit_temperature_logits(logits, labels)
    e1, _ = ece(softmax_logits(logits, t), labels)
    assert e0 > e1
    assert len(table) == 10


def test_fit_temperature_probs_keeps_argmax():
    rng = np.random.default_rng(1)
    p = rng.dirichlet([2, 2, 2, 2], size=200)
    labels = p.argmax(axis=1)
    t = fit_temperature_probs(p, labels)
    q = temper_probs(p, t)
    assert np.array_equal(p.argmax(1), q.argmax(1))


def test_load_calibration_defaults_when_missing(tmp_path):
    cal = load_calibration(tmp_path)
    assert cal["fitted"] is False
    assert cal["cnn_temperature"] == 1.0
    assert cal["rf_temperature"] == 1.0
    assert cal["weight_cnn"] + cal["weight_rf"] == pytest.approx(1.0)


def test_load_calibration_reads_and_normalizes_weights(tmp_path):
    import json
    (tmp_path / "diagnosis_calibration.json").write_text(json.dumps({
        "fitted": True, "cnn_temperature": 0.5, "rf_temperature": 2.0,
        "weight_cnn": 2.0, "weight_rf": 1.0,
    }), encoding="utf-8")
    cal = load_calibration(tmp_path)
    assert cal["fitted"] is True
    assert cal["cnn_temperature"] == 0.5
    assert cal["weight_cnn"] == pytest.approx(2 / 3)
    assert cal["weight_cnn"] + cal["weight_rf"] == pytest.approx(1.0)
