# -*- coding: utf-8 -*-
"""端到端：诊断结果必须带上校准参数、不确定性自评与模糊严重度。

这几项属于"可信度增强"：它们**不能改变结论**，但必须真的出现在结果里，
否则界面与报告增补的内容就成了摆设。
"""

from __future__ import annotations

from pathlib import Path

import pytest

onnxruntime = pytest.importorskip("onnxruntime")  # noqa: F841  顺序纪律：ORT 先于 Qt


def _test_records(manifest, state: str):
    return [r for r in manifest["records"]
            if r["split"] == "test" and r["state"] == state]


def test_fault_result_carries_calibration_and_severity(diag, manifest):
    recs = _test_records(manifest, "OR") or _test_records(manifest, "IR")
    assert recs, "清单里应有故障类测试记录"
    res = diag.diagnose_files([Path(recs[0]["path"])])[0]

    assert res.verdict.get("state") in ("OR", "IR"), res.verdict
    # ---- 校准 ----
    u = res.uncertainty
    assert u, "结果应带 uncertainty 字段"
    assert set(u["bma_probs"]) == {"Normal", "IR", "OR", "Ball"}
    assert sum(u["bma_probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert "cnn" in u["temperature"] and "rf" in u["temperature"]
    assert isinstance(u["review_required"], bool)
    if u["review_required"]:
        assert u["reasons"], "要求复核时必须给出理由"
    # ---- 模糊严重度 ----
    s = res.severity
    assert s.get("available") is True, s.get("note")
    assert s["level"] in ("轻微", "中等", "较重")
    assert s["rules"], "应包含触发规则"
    # 严重度只是交叉校验，不能覆盖最终尺寸
    assert res.verdict.get("size") in (None, "0.007 in", "0.014 in", "0.021 in")


def test_normal_result_skips_severity(diag, manifest):
    recs = _test_records(manifest, "Normal")
    assert recs, "清单里应有正常类测试记录"
    res = diag.diagnose_files([Path(recs[0]["path"])])[0]
    assert res.verdict.get("state") == "Normal"
    assert res.severity.get("available") is False
    assert res.uncertainty.get("review_required") in (True, False)


def test_temperature_does_not_change_argmax(diag, manifest):
    """温度校准只改概率的软硬，结论必须与未校准时一致。"""

    from bfda.calibration import softmax_logits
    from bfda.config import MODELS_DIR
    import numpy as np

    recs = _test_records(manifest, "Ball")
    assert recs
    x, _rpm, _key = diag.read_mat(Path(recs[0]["path"]))
    n_win = x.size // 4096
    win = x[: n_win * 4096].reshape(n_win, 1, 4096)
    mean, std = diag._model.norm
    xn = ((win - mean) / std).astype(np.float32)
    logits, _ = diag._model.diagnosis(xn)
    t = float(diag._calibration.get("cnn_temperature", 1.0))
    assert np.array_equal(logits.argmax(1), softmax_logits(logits, t).argmax(1))
    assert MODELS_DIR.exists()
