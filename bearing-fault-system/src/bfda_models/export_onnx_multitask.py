"""把诊断双头 CNN 与 RUL LSTM 导出为 ONNX（决策 D16/D18 的落地补充）。

为什么必须走这条路（实测结论，不是偏好）：
    PyQt5 先加载 Qt 的 DLL 之后，再 `import torch` 会崩：
        OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败
        Error loading "...\\torch\\lib\\c10.dll"
    也就是说 **Qt 与 torch 无法共存于同一进程**。GUI 必须用 PyQt5（D12），
    于是成品不能用 torch 推理 —— 必须走 ONNX Runtime（45 MB，且与 Qt 无冲突）。

    这同时把成品体积从 600 MB~1 GB 量级压到 200~300 MB，并去掉 PyInstaller 打包
    torch 这个最大风险点（原计划见 D2/(b)，本文件是该风险的实测处置）。

导出后**必须验证数值一致**：同一批真实样本，ONNX 与 PyTorch 的最大绝对差要足够小、
预测类别要逐样本一致 —— 否则就是"训练 90%、上线 60%"那类事故。

产出：
    models/cnn1d_multitask.onnx     双输出：state_logits / size_logits
    models/rul_lstm.onnx            单输出：归一化 RUL
    reports/onnx_export_consistency.json
用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.export_onnx_multitask
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from bfda.config import MODELS_DIR, REPORTS_DIR
from bfda.data.windows import WINDOW, build_window_set, load_manifest
from .multitask import N_SIZE, N_STATE, CNN1DMultiHead
from .rul_features import N_FEATURES
from .train_rul import SEQ_LEN, RULNet

OPSET = 17


def calibration_for_export(meta: dict, checkpoint: Path) -> dict:
    """Keep a calibration only while its source checkpoint is unchanged."""

    calibration = meta.get("interval_calibration") or {}
    if calibration.get("status") != "validated":
        return {"status": "unavailable", "reason": "尚未完成独立校准"}
    if (meta.get("source_ckpt") != checkpoint.name
            or meta.get("source_ckpt_size") != checkpoint.stat().st_size
            or abs(float(meta.get("source_ckpt_mtime", -1)) - checkpoint.stat().st_mtime) > 1e-6):
        return {"status": "unavailable", "reason": "checkpoint 已变化，需要重新校准"}
    return calibration


def export_diagnosis() -> dict:
    ck = MODELS_DIR / "cnn1d_multitask.pt"
    bundle = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = bundle["config"]
    model = CNN1DMultiHead(width=cfg["width"], dropout=cfg["dropout"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    class Wrapper(torch.nn.Module):
        """把 (state, size) 两个输出包成 ONNX 可直接命名的两个输出。"""

        def __init__(self, m: CNN1DMultiHead) -> None:
            super().__init__()
            self.m = m

        def forward(self, x: torch.Tensor):
            s, z = self.m(x)
            return s, z

    dummy = torch.zeros(2, 1, WINDOW, dtype=torch.float32)
    onnx_path = MODELS_DIR / "cnn1d_multitask.onnx"
    torch.onnx.export(
        Wrapper(model), (dummy,), str(onnx_path),
        input_names=["waveform"], output_names=["state_logits", "size_logits"],
        dynamic_axes={"waveform": {0: "batch"}, "state_logits": {0: "batch"},
                      "size_logits": {0: "batch"}},
        opset_version=OPSET, do_constant_folding=True,
    )

    # --- 数值一致性：拿真实测试集样本两边跑 ---
    import onnxruntime as ort

    man = load_manifest()
    ws = build_window_set(man, "test")
    mean, std = bundle["norm"]["mean"], bundle["norm"]["std"]
    x = ((ws.x - mean) / std).astype(np.float32)
    with torch.no_grad():
        ts, tz = model(torch.from_numpy(x))
        ts, tz = ts.numpy(), tz.numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    os_, oz = sess.run(["state_logits", "size_logits"], {"waveform": x})

    report = {
        "onnx_path": str(onnx_path),
        "opset": OPSET,
        "n_samples": int(x.shape[0]),
        "window": WINDOW,
        "state_max_abs_diff": float(np.max(np.abs(ts - os_))),
        "size_max_abs_diff": float(np.max(np.abs(tz - oz))),
        "state_class_agreement": bool(np.all(ts.argmax(1) == os_.argmax(1))),
        "size_class_agreement": bool(np.all(tz.argmax(1) == oz.argmax(1))),
        "classes": {"state": N_STATE, "size": N_SIZE},
    }
    report["pass"] = bool(report["state_max_abs_diff"] < 1e-4
                          and report["size_max_abs_diff"] < 1e-4
                          and report["state_class_agreement"]
                          and report["size_class_agreement"])

    # 权重之外的推理元数据单独落盘：ONNX 图里没有归一化统计量与类别名，
    # 缺了它们推理结果就是错的（这一条在 RUL 那边已经吃过一次亏，见 §I6）
    (MODELS_DIR / "diagnosis_onnx_meta.json").write_text(json.dumps({
        "window": WINDOW,
        "norm": {"mean": bundle["norm"]["mean"], "std": bundle["norm"]["std"]},
        # 温度缺失时的填补值（B02）—— 在线路径必须用它而不是 0
        "temp_default": bundle.get("temp_default", 0.0),
        "temp_source": bundle.get("temp_source", ""),
        "state_names": ["Normal", "IR", "OR", "Ball"],
        "size_names": ["0.007 in", "0.014 in", "0.021 in", "0.028 in"],
        "width": cfg["width"], "dropout": cfg["dropout"],
        "inputs": ["waveform"], "outputs": ["state_logits", "size_logits"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _expected_error() -> list[dict]:
    """从评估报告里取"换轴承时的实测误差"。

    `error_band_h` 是训练残差的统计（MAD 约 0.07 h），而实际换轴承的误差是
    1.9 h 量级（相差 28 倍）。两个数字都得告诉用户，否则他会把窄区间当可信范围。
    这里从评估报告把后者取出来。
    """

    rp = REPORTS_DIR / "rul_report.json"
    if not rp.exists():
        return []
    try:
        r = json.loads(rp.read_text(encoding="utf-8"))
    except Exception:                                          # noqa: BLE001
        return []
    out: list[dict] = []
    for scope, models in (r.get("models") or {}).items():
        if not scope.startswith("全量"):
            continue
        lstm = (models or {}).get("LSTM") or {}
        if lstm.get("mae_h") is not None:
            out.append({"scope": scope, "segment": "整体", "n": lstm.get("n"),
                        "mae_h": lstm.get("mae_h"), "rmse_h": lstm.get("rmse_h")})
        for seg in lstm.get("segments") or []:
            if seg.get("mae_h") is not None:
                out.append({"scope": scope, "segment": seg.get("segment"),
                            "n": seg.get("n"), "mae_h": seg.get("mae_h")})
        break
    return out


def export_rul() -> dict:
    ck = MODELS_DIR / "rul_lstm.pt"
    existing_meta = {}
    meta_path = MODELS_DIR / "rul_onnx_meta.json"
    if meta_path.exists():
        try:
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_meta = {}
    bundle = torch.load(ck, map_location="cpu", weights_only=False)
    net = RULNet(n_features=N_FEATURES, hidden=bundle.get("hidden", 64),
                 layers=bundle.get("layers", 2))
    net.load_state_dict(bundle["state_dict"])
    net.eval()

    seq_len = int(bundle.get("seq_len", SEQ_LEN))
    # 用 batch=4 的 dummy 导出：LSTM 末尾有 Squeeze，若 dummy 用 batch=1，
    # 追踪出来的图会把 batch 固定成 1，之后喂 batch>1 会报
    # "Expected shape from model of {1} does not match actual shape of {2}"。
    dummy = torch.zeros(4, seq_len, N_FEATURES, dtype=torch.float32)
    onnx_path = MODELS_DIR / "rul_lstm.onnx"
    torch.onnx.export(
        net, (dummy,), str(onnx_path),
        input_names=["features"], output_names=["rul_norm"],
        dynamic_axes={"features": {0: "batch"}, "rul_norm": {0: "batch"}},
        opset_version=OPSET, do_constant_folding=True,
    )

    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, seq_len, N_FEATURES)).astype(np.float32)
    with torch.no_grad():
        t = net(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    o = sess.run(["rul_norm"], {"features": x})[0]
    diff = float(np.max(np.abs(t - o)))
    (MODELS_DIR / "rul_onnx_meta.json").write_text(json.dumps({
        "seq_len": seq_len, "n_features": N_FEATURES,
        "hidden": bundle.get("hidden", 64), "layers": bundle.get("layers", 2),
        "feature_names": bundle.get("feature_names", []),
        "norm": {"mean": bundle["norm"]["mean"], "std": bundle["norm"]["std"]},
        # 温度缺失时的填补值（B02）—— 在线路径必须用它，而不是写死 0。
        # 实测训练集温度中位数约 102 °C，填 0 会让输入在归一化空间里整体偏移，
        # 真实模型对同样输入的 RUL 相差可达 0.78 h（代码审查用合成输入实测）。
        "temp_default": bundle.get("temp_default", 0.0),
        "temp_source": bundle.get("temp_source", ""),
        "exp_threshold": bundle.get("exp_threshold"),
        # 训练残差参考范围只用于离线诊断；只有独立校准流程生成的 validated 区间才会被推理端使用。
        "intervals_reference": bundle.get("intervals", []),
        "interval_calibration": calibration_for_export(existing_meta, ck),
        # 训练残差的误差带统计（MAD 约 0.07 h）—— 它只反映**同一轴承内部**的波动。
        "error_band_h": bundle.get("error_band_h", []),
        # ★ **换轴承时的实测误差**（MAE 约 1.9 h），取自评估报告。
        #   为什么要单独存：实测区间覆盖率只有 4%（标称 80%）——
        #   训练残差 MAD 0.07 h，而换一个**新**轴承的误差是 1.9 h（相差 28 倍）。
        #   误差的主导项是**轴承间方差**，训练残差约束不了它。
        #   两个数字都告诉用户，他才不会把那个窄区间当成可信范围。
        "expected_error_h": _expected_error(),
        # ★ 一致性闸门：记下源 checkpoint 的指纹与 mtime。
        #   实测踩过：重训了 `.pt` 忘了重导出，成品里跑的还是旧模型
        #   （max|Δ| 0.514，在归一化 RUL 尺度上相当于数小时）。
        #   有了这两个字段，加载时就能发现"模型与元数据不是一对"。
        "source_ckpt": ck.name,
        "source_ckpt_mtime": round(ck.stat().st_mtime, 3),
        "source_ckpt_size": int(ck.stat().st_size),
        "inputs": ["features"], "outputs": ["rul_norm"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"onnx_path": str(onnx_path), "opset": OPSET, "seq_len": seq_len,
            "n_features": N_FEATURES, "max_abs_diff": diff,
            "pass": bool(diff < 1e-4)}


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    d = export_diagnosis()
    print("诊断模型（双头）导出：")
    print(f"  {d['onnx_path']}")
    print(f"  {d['n_samples']} 个真实测试样本，state 最大差 {d['state_max_abs_diff']:.3e}，"
          f"size 最大差 {d['size_max_abs_diff']:.3e}")
    print(f"  类别逐样本一致：state={d['state_class_agreement']}，size={d['size_class_agreement']}"
          f"  ⇒ {'通过' if d['pass'] else '未通过'}")

    r = export_rul()
    print("\nRUL 模型导出：")
    print(f"  {r['onnx_path']}")
    print(f"  最大绝对差 {r['max_abs_diff']:.3e}  ⇒ {'通过' if r['pass'] else '未通过'}")

    out = REPORTS_DIR / "onnx_export_consistency.json"
    out.write_text(json.dumps({"diagnosis": d, "rul": r, "opset": OPSET,
                               "reason": "Qt 与 torch 无法共存于同一进程"
                                         "（WinError 1114 loading c10.dll），"
                                         "成品必须用 ONNX Runtime 推理"},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{out}")
    return 0 if (d["pass"] and r["pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
