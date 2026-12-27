# -*- coding: utf-8 -*-
"""融合判定与尺寸屏蔽 —— 审查 #2 的核心。

★ 教训：这里的测试**一律用真实字段名**。
之前用手工构造的字典（多写了 state_confidence）导致"RF 永远拿不到置信度"
这个 bug 在 120 项回归里都没暴露。所以下面既测合成场景，也测真实管线产出。
"""

import numpy as np
import pytest


def _mk(rr, cn, cc, rn, rc):
    rr.cnn = {"state_top1": cn, "state_confidence": cc, "size_top1": None,
              "window_agreement": 1.0}
    rr.handcrafted = {"state_top1": rn, "state_confidence": rc, "size_top1": None,
                      "window_agreement": 1.0}
    rr.warnings = []
    return rr


def test_rf_wins_when_more_confident(diag, rr):
    v = diag._verdict(_mk(rr, "Normal", 0.60, "IR", 0.95))
    assert v["state"] == "IR"
    assert v["state_path"] == "手工特征"
    assert v["state_confidence"] == pytest.approx(0.95, abs=1e-6)


def test_cnn_wins_when_more_confident(diag, rr):
    v = diag._verdict(_mk(rr, "Ball", 0.93, "IR", 0.55))
    assert v["state"] == "Ball"
    assert v["state_path"] == "CNN"


def test_normal_has_no_size(diag, rr):
    r = _mk(rr, "Normal", 0.99, "Normal", 0.99)
    r.cnn["size_probs"] = {"0.007 in": 0.4, "0.014 in": 0.6}
    v = diag._verdict(r)
    assert v["state"] == "Normal" and v["size"] is None
    assert "size_probs" not in r.cnn, "Normal 时不该保留尺寸分布"


def test_rf_produces_state_confidence_in_real_pipeline(diag, a_test_signal):
    """真实管线必须写出 state_confidence（否则融合逻辑永远选 CNN）。"""

    x, rpm = a_test_signal
    res = diag.diagnose_signal(np.asarray(x).ravel()[:4096 * 3].astype(np.float32),
                               1797.0, source="real")
    assert "state_confidence" in res.handcrafted
    assert 0.0 <= float(res.handcrafted["state_confidence"]) <= 1.0


def test_mask_size_probs_stable_with_extreme_logits():
    from bfda.ort_backend import mask_size_probs

    st = np.zeros((1, 4), np.float32)
    st[0, 2] = 5.0                                  # 预测为 OR
    sl = np.array([[0.0, 0.0, 0.0, 300.0]], np.float32)   # 0.028 的 logit 极大
    p = mask_size_probs(st, sl)
    assert p.sum() == pytest.approx(1.0, abs=1e-6), "屏蔽后仍应是概率分布"
    assert p[0, 3] == 0.0


def test_normal_mask_is_all_zero_not_fake_probability():
    from bfda.ort_backend import mask_size_probs

    st = np.zeros((1, 4), np.float32)
    st[0, 0] = 5.0                                  # Normal
    p = mask_size_probs(st, np.zeros((1, 4), np.float32))
    assert p.sum() == 0.0, "Normal 没有尺寸，应为全 0（调用方据此显示「—」）"
