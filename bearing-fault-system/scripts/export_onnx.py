"""导出 ONNX 并**验证与 PyTorch 数值一致**。

为什么必须验证：软件最终用 ONNX Runtime 推理（甩掉 1~2 GB 的 PyTorch），
若导出后的图与训练时不是同一个函数，"训练 90% / 上线 60%" 就是这类事故。
判据：同一批真实样本，两边输出的最大绝对差 < 1e-4，且预测类别逐样本一致。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from bfda.data import dataset as dsmod  # noqa: E402
from bfda_models.cnn1d import CNN1D  # noqa: E402

CKPT = MODELS_DIR / "cnn1d_cwru.pt"
ONNX_OUT = MODELS_DIR / "cnn1d_cwru.onnx"


def main() -> int:
    ckpt = torch.load(CKPT, weights_only=False)
    classes = ckpt["classes"]
    mean, std = ckpt["mean"], ckpt["std"]
    window = ckpt["window"]

    model = CNN1D(n_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.zeros(1, 1, window, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(ONNX_OUT),
        input_names=["waveform"], output_names=["logits"],
        dynamic_axes={"waveform": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"ONNX 已导出 -> {ONNX_OUT}  ({ONNX_OUT.stat().st_size / 1024:.1f} KB)")

    # ---- 一致性验证：用测试集全部样本 ----
    import onnxruntime as ort

    d = dsmod.load(PROCESSED_DIR / "cwru_1168.npz")
    X, y, splits = d["X"], d["y"].astype(np.int64), d["splits"]
    te = splits == "test"
    Xte = ((X[te] - mean) / (std + 1e-8)).astype(np.float32)
    yte = y[te]

    with torch.no_grad():
        torch_logits = model(torch.from_numpy(Xte)[:, None, :]).numpy()

    sess = ort.InferenceSession(str(ONNX_OUT), providers=["CPUExecutionProvider"])
    onnx_logits = sess.run(["logits"], {"waveform": Xte[:, None, :]})[0]

    max_abs = float(np.abs(torch_logits - onnx_logits).max())
    same_cls = bool((torch_logits.argmax(1) == onnx_logits.argmax(1)).all())
    acc_pt = float((torch_logits.argmax(1) == yte).mean())
    acc_ort = float((onnx_logits.argmax(1) == yte).mean())

    print(f"\n样本数 {Xte.shape[0]}")
    print(f"torch vs onnx 最大绝对差 {max_abs:.3e}   预测类别一致 {same_cls}")
    print(f"torch 测试准确率 {acc_pt:.4f}   onnxruntime 测试准确率 {acc_ort:.4f}")

    onnx_providers = sess.get_providers()
    ok = max_abs < 1e-4 and same_cls and abs(acc_pt - acc_ort) < 1e-9
    print(f"\n判定：{'一致 ✓ 可上线' if ok else '不一致 ✗ 禁止使用该 ONNX'}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "onnx_consistency.json"
    out.write_text(json.dumps({
        "onnx_path": str(ONNX_OUT),
        "n_samples": int(Xte.shape[0]),
        "max_abs_diff": max_abs,
        "class_agreement": same_cls,
        "torch_test_accuracy": acc_pt,
        "onnx_test_accuracy": acc_ort,
        "onnx_providers": onnx_providers,
        "opset": 17,
        "pass": bool(ok),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
