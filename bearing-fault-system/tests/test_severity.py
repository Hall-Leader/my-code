# -*- coding: utf-8 -*-
"""模糊严重度：分级要单调、规则要可追溯、缺特征时不能抛异常。"""

from __future__ import annotations

import numpy as np

from bfda.features import FEATURE_NAMES
from bfda.severity import assess, size_level

N = len(FEATURE_NAMES)
_META = {
    "feature_names": list(FEATURE_NAMES),
    "mean": [0.0] * N,
    "std": [1.0] * N,
}


def _feat(**kw) -> np.ndarray:
    x = np.zeros(N)
    for name, val in kw.items():
        idx = FEATURE_NAMES.index(name)
        x[idx] = float(val)
    return x


def test_size_level_mapping():
    assert size_level("0.007 in") == "轻微"
    assert size_level("0.021 in") == "较重"
    assert size_level(None) is None


def test_normal_state_has_no_severity():
    out = assess(_feat(kurtosis=5.0), _META, state="Normal", size_label=None)
    assert out["available"] is False
    assert "正常" in out["note"]


def test_high_impulsiveness_gives_heavy_level_and_rules():
    f = _feat(kurtosis=3.0, crest=3.0, rms=1.5, bpfo_ratio=3.0)
    out = assess(f, _META, state="OR", size_label="0.021 in")
    assert out["available"] is True
    assert out["level"] == "较重"
    assert out["score"] > 0.68
    assert out["rules"], "应给出触发规则"
    assert out["rules"][0]["rule"]
    assert out["agreement"] == "一致"


def test_low_features_give_mild_level():
    out = assess(_feat(), _META, state="OR", size_label="0.007 in")
    assert out["available"] is True
    assert out["level"] == "轻微"
    assert out["agreement"] == "一致"


def test_mismatch_with_size_is_flagged():
    # 特征强（较重）但尺寸档只有 0.007（轻微）→ 相差 2 档
    out = assess(_feat(kurtosis=4.0, crest=4.0, bpfo_ratio=4.0), _META,
                 state="OR", size_label="0.007 in")
    assert out["level"] == "较重"
    assert out["agreement"] == "不一致"
    assert "建议复核" in out["note"]


def test_bad_meta_degrades_without_raising():
    out = assess(np.zeros(N), {}, state="IR", size_label="0.014 in")
    assert "available" in out          # 不抛异常即可；是否可用取决于数据


def test_rule_trace_is_readable():
    out = assess(_feat(kurtosis=3.0, crest=3.0, bpfi_ratio=3.0), _META,
                 state="IR", size_label="0.014 in")
    text = " ".join(r["rule"] for r in out["rules"])
    assert "峭度" in text or "BPFI" in text
