"""ONNX Runtime 推理后端（成品唯一使用的后端）。

为什么不是 torch（**实测结论，不是偏好**）：
    PyQt5 先加载 Qt 的 DLL 之后，`import torch` 会崩：
        OSError: [WinError 1114] DLL 初始化例程失败 → 加载 c10.dll 失败
    即 **Qt 与 torch 无法共存于同一进程**。GUI 必须是 PyQt5（D12），
    于是成品只能用 ONNX Runtime。附带收益：免掉 PyInstaller 打包 torch
    （546 MB、最经典的 hooks 事故源），成品体积从 600 MB~1 GB 量级降到 200~300 MB。

数值一致性已实测（`reports/onnx_export_consistency.json`）：
    诊断双头：350/496 个真实样本，state/size 类别逐样本一致；
    RUL LSTM：最大绝对差 1.58e-06。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import MODELS_DIR


class OrtModel:
    """轻量 ONNX Runtime 包装：一次建会话，按名取输出。"""

    def __init__(self, onnx_path: Path, meta_path: Path) -> None:
        import onnxruntime as ort

        if not onnx_path.exists():
            raise FileNotFoundError(f"缺少 ONNX 模型 {onnx_path}（先运行 models.export_onnx_multitask）")
        if not meta_path.exists():
            raise FileNotFoundError(f"缺少推理元数据 {meta_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0          # 交给 ORT 自己按核数决定
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.onnx_path = onnx_path
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def run(self, **inputs: np.ndarray) -> list[np.ndarray]:
        missing = set(self.input_names) - set(inputs)
        if missing:
            raise ValueError(f"缺少输入 {sorted(missing)}；需要 {self.input_names}")
        return self.session.run(self.output_names, {k: np.asarray(v) for k, v in inputs.items()})

    # ---- 语义化封装
    def diagnosis(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (state_logits, size_logits)。x: (B, 1, W) float32。"""

        outs = self.run(waveform=x.astype(np.float32))
        return outs[0], outs[1]

    def rul(self, x: np.ndarray) -> np.ndarray:
        """返回归一化 RUL。x: (B, L, F) float32。"""

        arr = np.asarray(x, dtype=np.float32)
        # ★ 空 batch 必须在进 ORT 之前拦下来：实测把 shape (0,64,7) 直接交给 ORT
        #   会把**进程直接打死**（退出码 0xC0000409 STATUS_STACK_BUFFER_OVERRUN，
        #   没有 traceback）。公开接口不应把进程打死；同进程里 diagnosis 的 B=0 是正常的。
        if arr.ndim != 3:
            raise ValueError(f"RUL 输入应为 3 维 (B, seq_len, n_features)，实得 {arr.ndim} 维")
        if arr.shape[0] == 0:
            return np.zeros((0, 1), dtype=np.float32)
        want_len = int(self.meta.get("seq_len", arr.shape[1]))
        want_f = int(self.meta.get("n_features", arr.shape[2]))
        if arr.shape[1] != want_len or arr.shape[2] != want_f:
            raise ValueError(f"RUL 输入形状 {arr.shape[1:]} 与模型要求 "
                             f"({want_len}, {want_f}) 不一致")
        return self.run(features=arr)[0]

    @property
    def norm(self) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray(self.meta["norm"]["mean"], dtype=np.float32)
        s = np.asarray(self.meta["norm"]["std"], dtype=np.float32)
        s = np.where(s > 1e-12, s, 1.0)
        return m, s


def load_diagnosis_model(models_dir: Path | None = None) -> OrtModel:
    md = models_dir or MODELS_DIR
    return OrtModel(md / "cnn1d_multitask.onnx", md / "diagnosis_onnx_meta.json")


def load_rul_model(models_dir: Path | None = None) -> OrtModel:
    md = models_dir or MODELS_DIR
    return OrtModel(md / "rul_lstm.onnx", md / "rul_onnx_meta.json")


def mask_size_probs(state_logits: np.ndarray, size_logits: np.ndarray) -> np.ndarray:
    """按**预测类型**屏蔽无样本支撑的尺寸类别（D16），返回重新归一化的概率。

    外圈没有 0.028 英寸样本（§F1），输出它等于给出没有依据的答案。
    """

    from .labels import VALID_SIZE_BY_STATE

    def softmax(v: np.ndarray) -> np.ndarray:
        v = v - v.max(axis=-1, keepdims=True)
        e = np.exp(v)
        return e / e.sum(axis=-1, keepdims=True)

    state = state_logits.argmax(axis=-1)
    # ★ **先屏蔽 logits，再 softmax**。
    #   旧写法先 softmax 再置零重归一：若被屏蔽类占了绝大部分概率
    #   （实测 `size_logits=[0,0,0,300]`），剩余类重归一后可能全为 0 或下溢，
    #   于是 `argmax` 回落到索引 0（0.007 in）—— **给出一个凭空来的尺寸**。
    #   将 logit 置为 -∞ 后，概率分布本身只定义在允许类上，数值上永远稳定。
    masked = np.array(size_logits, dtype=np.float64, copy=True)
    allowed_rows = np.zeros(masked.shape[0], dtype=bool)
    for i, st in enumerate(state.tolist()):
        allowed = VALID_SIZE_BY_STATE.get(int(st), ())
        keep = np.zeros(masked.shape[1], dtype=bool)
        if allowed:
            keep[list(allowed)] = True
            allowed_rows[i] = True
        masked[i, ~keep] = -np.inf
    # 全部类型都没有有效尺寸（如全波 Normal）的行，直接给 0
    masked[~allowed_rows, :] = -np.inf
    with np.errstate(invalid="ignore"):
        probs = np.exp(masked - np.nanmax(masked, axis=-1, keepdims=True))
    probs[~np.isfinite(probs)] = 0.0
    total = probs.sum(axis=-1, keepdims=True)
    probs = np.divide(probs, total, out=np.zeros_like(probs), where=total > 0)
    return probs


def main() -> int:
    """自检：跑一遍真实测试样本，确认 ONNX 路径的类别与 PyTorch 版一致。"""

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from .config import REPORTS_DIR
    from .data.windows import WINDOW, build_window_set, load_manifest

    man = load_manifest()
    ws = build_window_set(man, "test")
    m = load_diagnosis_model()
    print(f"诊断 ONNX 已装载：{m.onnx_path.name}")
    print(f"  输入 {m.input_names}，输出 {m.output_names}")

    xs = ws.x
    # ⚠️ 必须先用训练集归一化统计量标准化再喂模型。
    # 漏掉这一步实测会让准确率从 1.0000 掉到 0.7460 —— 本文件的自检首版就是这么错的，
    # 而它恰恰证明了"归一化参数必须随模型一起交付"（所以导出时写了 *_onnx_meta.json）。
    mean, std = m.norm
    xs = ((xs - mean) / std).astype(np.float32)
    ls_all, lz_all = [], []
    for i in range(0, xs.shape[0], 256):
        a, b = m.diagnosis(xs[i:i + 256])
        ls_all.append(a)
        lz_all.append(b)
    ls = np.concatenate(ls_all)
    lz = np.concatenate(lz_all)
    pred_state = ls.argmax(1)
    acc = float((pred_state == ws.y_state).mean())
    print(f"  类型准确率 {acc:.4f}（{len(ws)} 个测试窗）")

    sz = mask_size_probs(ls, lz)
    fault = ws.y_size >= 0
    pred_size = sz.argmax(1)
    size_acc = float((pred_size[fault] == ws.y_size[fault]).mean())
    print(f"  尺寸准确率（屏蔽无样本类别后）{size_acc:.4f}（{int(fault.sum())} 个故障窗）")

    # 与 torch 版报告对照
    rep = REPORTS_DIR / "diagnosis_multitask.json"
    if rep.exists():
        r = json.loads(rep.read_text(encoding="utf-8"))["test"]
        print(f"  PyTorch 版报告：类型 {r['state']['accuracy']}，尺寸 {r['size']['accuracy']}"
              f"  ⇒ {'一致' if abs(acc - r['state']['accuracy']) < 1e-3 else '不一致，需排查'}")

    rp = load_rul_model()
    print(f"\nRUL ONNX 已装载：{rp.onnx_path.name}，输入 {rp.input_names}，输出 {rp.output_names}")
    L, F = rp.meta["seq_len"], rp.meta["n_features"]
    dummy = np.zeros((2, L, F), dtype=np.float32)
    out = rp.rul(dummy)
    print(f"  零输入输出 {out.tolist()}（形状 {out.shape}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
