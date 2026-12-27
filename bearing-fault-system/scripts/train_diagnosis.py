"""训练 1D-CNN 诊断模型（train/test 单次划分），并按报告 §4.4 输出评估。

要点：
1. 归一化口径：只用 **train** 的 mean/std（报告 §3.3「训练集与测试集使用同一统计口径」），
   参数随模型一起保存，推理时必须复用，否则线上结果与离线评估对不上。
2. 类别不平衡：Normal 占 35%、Ball 只占 17%，用类频倒数加权，避免模型躺平预测多数类。
3. 评估除了准确率，必须给**混淆矩阵**与每类 P/R/F1 —— 因为"全猜 Normal"就有 33.7% 准确率，
   单看准确率会骗人。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from bfda.data import dataset as dsmod  # noqa: E402
from bfda_models.cnn1d import CNN1D, count_params  # noqa: E402

SEED = 42
EPOCHS = 40
BATCH = 64
LR = 1e-3
NPZ = PROCESSED_DIR / "cwru_1168.npz"


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    d = dsmod.load(NPZ)
    X, y, splits = d["X"], d["y"].astype(np.int64), d["splits"]
    classes = [str(c) for c in d["classes"]]
    tr, te = splits == "train", splits == "test"

    # 只用 train 统计量做 z-score
    mean = float(X[tr].mean())
    std = float(X[tr].std())
    Xn = ((X - mean) / (std + 1e-8)).astype(np.float32)

    def to_t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a)

    Xtr = to_t(Xn[tr])[:, None, :]
    ytr = to_t(y[tr])
    Xte = to_t(Xn[te])[:, None, :]
    yte = to_t(y[te])

    # 类频倒数加权（不平衡）
    counts = np.bincount(y[tr], minlength=len(classes)).astype(np.float64)
    w = counts.sum() / (len(classes) * np.maximum(counts, 1))
    class_weight = torch.tensor(w, dtype=torch.float32)
    print(f"类别权重（类频倒数）：{dict(zip(classes, np.round(w, 3)))}")

    model = CNN1D(n_classes=len(classes))
    print(f"模型参数量：{count_params(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss(weight=class_weight)

    n = int(Xtr.shape[0])
    history = []
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = crit(out, ytr[idx])
            loss.backward()
            opt.step()
            total += float(loss) * idx.numel()
        sched.step()
        if ep % 10 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                acc = float((model(Xtr).argmax(1) == ytr).float().mean())
            print(f"epoch {ep:>3}/{EPOCHS}  loss={total / n:.4f}  train_acc={acc:.4f}")
        history.append(total / n)

    # ---- 评估 ----
    model.eval()
    with torch.no_grad():
        logits = model(Xte)
        pred = logits.argmax(1).numpy()
        prob = torch.softmax(logits, 1).numpy()
    ytrue = yte.numpy()

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    acc = accuracy_score(ytrue, pred)
    macro_f1 = f1_score(ytrue, pred, average="macro")
    cm = confusion_matrix(ytrue, pred, labels=list(range(len(classes))))
    report_txt = classification_report(ytrue, pred, labels=list(range(len(classes))),
                                       target_names=classes, digits=4, zero_division=0)

    # 基线：全猜多数类
    baseline = float(np.bincount(ytrue, minlength=len(classes)).max() / ytrue.size)

    print("\n=== 测试集评估（350 样本）===")
    print(f"准确率 {acc:.4f}   宏平均 F1 {macro_f1:.4f}   （全猜多数类基线 {baseline:.4f}）")
    print(report_txt)
    print("混淆矩阵（行=真实，列=预测）")
    print(f"{'':>8}" + "".join(f"{c:>9}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c:>8}" + "".join(f"{v:>9}" for v in cm[i]))

    # ---- 保存 ----
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "cnn1d_cwru.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "mean": mean,
        "std": std,
        "window": int(X.shape[1]),
        "fs": 12000,
        "seed": SEED,
        "test_acc": acc,
        "macro_f1": macro_f1,
    }, ckpt_path)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": "CNN1D",
        "params": count_params(model),
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
        "seed": SEED,
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "class_counts_train": {c: int(counts[i]) for i, c in enumerate(classes)},
        "class_weight": {c: float(w[i]) for i, c in enumerate(classes)},
        "test_accuracy": float(acc),
        "test_macro_f1": float(macro_f1),
        "majority_baseline": baseline,
        "confusion_matrix": cm.tolist(),
        "per_class_report": classification_report(
            ytrue, pred, labels=list(range(len(classes))), target_names=classes,
            digits=4, zero_division=0, output_dict=True),
        "normalization": {"mean": mean, "std": std, "source": "train only"},
        "checkpoint": str(ckpt_path),
    }
    out = REPORTS_DIR / "diagnosis_train_report.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n模型 -> {ckpt_path}")
    print(f"评估 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
