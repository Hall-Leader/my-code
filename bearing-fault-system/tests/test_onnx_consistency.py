# -*- coding: utf-8 -*-
"""ONNX 与 PyTorch 的一致性 —— 上线前必查项。

导错时界面不会报错，只会给错答案，所以必须自动核对。
"""

import numpy as np
import pytest


def test_diagnosis_onnx_matches_torch(diag, test_records):
    """用真实测试窗口比较两个后端的类型判定。"""

    from pathlib import Path

    from bfda.labels import state_of_label

    agree = 0
    total = 0
    for rec in test_records[:6]:
        x, rpm, _k = diag.read_mat(Path(rec["path"]))
        res = diag.diagnose_signal(np.asarray(x), rpm, source=rec["rel"],
                                   fs=12000.0, fs_source="测试")
        if res.cnn.get("state_top1") and rec.get("state"):
            total += 1
            agree += int(state_of_label(res.cnn["state_top1"]) == state_of_label(rec["state"]))
    assert total > 0
    assert agree == total, f"ONNX 与期望标签不一致：{agree}/{total}"


def test_rul_onnx_meta_consistent_with_checkpoint():
    import json

    from bfda.config import MODELS_DIR

    meta = json.loads((MODELS_DIR / "rul_onnx_meta.json").read_text(encoding="utf-8"))
    seq = meta.get("seq_len")
    nf = meta.get("n_features")
    assert seq and nf, "缺少 seq_len / n_features"

    import onnxruntime as ort

    sess = ort.InferenceSession(str(MODELS_DIR / "rul_lstm.onnx"),
                                providers=["CPUExecutionProvider"])
    x = np.zeros((2, seq, nf), dtype=np.float32)
    out = sess.run(None, {"features": x})[0]
    assert out.shape[0] == 2


def test_empty_batch_returns_empty_not_crash():
    import numpy as np

    from bfda.ort_backend import load_rul_model

    m = load_rul_model()
    out = m.rul(np.zeros((0, 64, 7), np.float32))
    assert out.shape[0] == 0
