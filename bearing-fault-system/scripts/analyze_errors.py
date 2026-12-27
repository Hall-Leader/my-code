"""诊断模型的错误分析：IR→OR 的混淆究竟发生在哪些记录上。

单看混淆矩阵只知道"29 个内圈被判成外圈"，看不出原因。
本脚本按**来源记录**拆开，回答：是全部 IR 记录都在掉，还是只有某几条？
若集中在同尺寸、同载荷的少数记录上，说明模型对该工况的判别边界有问题，
而不是整体能力不足 —— 这两者的处置方式完全不同。
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from bfda.data import dataset as dsmod  # noqa: E402
from bfda_models.cnn1d import CNN1D  # noqa: E402


def main() -> int:
    d = dsmod.load(PROCESSED_DIR / "cwru_1168.npz")
    X, y, splits, recs = d["X"], d["y"].astype(np.int64), d["splits"], d["record_ids"]
    classes = [str(c) for c in d["classes"]]

    ckpt = torch.load(MODELS_DIR / "cnn1d_cwru.pt", weights_only=False)
    model = CNN1D(n_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    mean, std = ckpt["mean"], ckpt["std"]
    Xn = ((X - mean) / (std + 1e-8)).astype(np.float32)
    te = splits == "test"

    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(Xn[te])[:, None, :]), 1).numpy()
    pred = prob.argmax(1)
    ytrue = y[te]
    rtrue = recs[te]

    print(f"{'记录':<12} {'真实':<7} {'样本':>5} {'正确':>5} {'准确率':>7}  误判分布")
    print("-" * 78)

    rows = []
    for rec in sorted(set(rtrue.tolist())):
        m = rtrue == rec
        n = int(m.sum())
        true_cls = classes[int(ytrue[m][0])]
        n_ok = int((pred[m] == ytrue[m]).sum())
        wrong = Counter(classes[p] for p, t in zip(pred[m], ytrue[m]) if p != t)
        wrong_str = ", ".join(f"{k}×{v}" for k, v in wrong.most_common()) or "-"
        print(f"{rec:<12} {true_cls:<7} {n:>5} {n_ok:>5} {n_ok / n:>7.3f}  {wrong_str}")
        rows.append({
            "record": rec, "true": true_cls, "n": n, "correct": n_ok,
            "accuracy": round(n_ok / n, 4),
            "misclassified_as": {k: v for k, v in wrong.items()},
            "mean_confidence": round(float(prob[m].max(1).mean()), 4),
        })

    # 只看错判样本的平均置信度 —— 高置信度错判比低置信度错判更危险
    wrong_mask = pred != ytrue
    if wrong_mask.any():
        print(f"\n错判样本 {int(wrong_mask.sum())} 个，平均置信度 "
              f"{float(prob[wrong_mask].max(1).mean()):.4f}"
              f"（全部样本平均 {float(prob.max(1).mean()):.4f}）")

    import json
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "diagnosis_error_analysis.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
