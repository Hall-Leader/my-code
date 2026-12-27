# -*- coding: utf-8 -*-
"""结论卡片：模型自评要求复核时，提示必须出现在首屏文案里。

为什么单独测：置信度百分比很显眼，但"两路不一致 / 窗口一致率低"这类证据
如果只写进技术细节，用户根本不会看。卡片文案是唯一会被认真读的地方。
"""

from __future__ import annotations

from types import SimpleNamespace

from bfda.gui.plain import verdict_verdict


def _res(**kw):
    base = {"verdict": {"state": "IR", "size": "0.014 in", "state_confidence": 0.93,
                        "state_source": "CNN 与手工特征一致"},
            "uncertainty": {}, "warnings": []}
    base.update(kw)
    return SimpleNamespace(**base)


def test_review_hint_overrides_reassuring_advice():
    r = _res(uncertainty={"review_required": True,
                          "reasons": ["两路结论不一致（CNN=IR，手工=Normal）"]})
    info = verdict_verdict(r)
    assert info["review"] is True
    assert "建议复核" in info["advice"]
    assert "不建议直接停机检修" in info["advice"]


def test_normal_with_review_is_not_sold_as_certain():
    r = _res(verdict={"state": "Normal", "size": None, "state_confidence": 0.96,
                      "state_source": "CNN 与手工特征一致"},
             uncertainty={"review_required": True,
                          "reasons": ["CNN 窗口一致率偏低（62%）"]})
    info = verdict_verdict(r)
    assert info["level"] == "ok"
    assert "复核" in info["advice"]
    assert "不够确定" in info["sub"]


def test_no_review_keeps_original_wording():
    info = verdict_verdict(_res())
    assert info["review"] is False
    assert "建议复核" not in info["advice"]
    assert "停机检修" not in info["advice"]



def test_high_confidence_review_card_labels_model_score_and_keeps_review_reason():
    r = _res(verdict={"state": "IR", "size": "0.014 in", "state_confidence": 1.0},
             uncertainty={"review_required": True,
                          "reasons": ["两路结论不一致（CNN=IR，手工=Normal）"]})
    info = verdict_verdict(r)
    assert "模型置信度" in info["confidence"]
    assert "100%" not in info["confidence"]
    assert "建议复核" in info["confidence"]
    assert "两路结论不一致" in info["advice"]
