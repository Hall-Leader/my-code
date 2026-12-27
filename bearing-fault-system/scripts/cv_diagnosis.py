"""5 折按记录分组交叉验证（报告 §4.4 的硬要求）。

两条纪律：
1. **分组划分**：以"记录"为 group，同一记录的窗不跨折 —— 否则相邻窗高度相关，
   CV 分数会虚高。
2. **折内归一化**：每一折的 mean/std 只用该折的训练部分计算。若用全局统计量，
   验证折的信息会通过归一化泄漏进训练。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bfda.config import PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from bfda.data import dataset as dsmod  # noqa: E402
from bfda_models.cnn1d import CNN1D, count_params  # noqa: E402

SEED = 42
N_SPLITS = 5
EPOCHS = 30
BATCH = 64
LR = 1e-3


def train_one(Xtr: np.ndarray, ytr: np.ndarray, n_classes: int, seed: int) -> CNN1D:
    torch.manual_seed(seed)
    mean, std = float(Xtr.mean()), float(Xtr.std())
    Xn = ((Xtr - mean) / (std + 1e-8)).astype(np.float32)

    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))

    model = CNN1D(n_classes=n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    Xt = torch.from_numpy(Xn)[:, None, :]
    yt = torch.from_numpy(ytr)
    n = int(Xt.shape[0])
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = crit(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()

    model._norm = (mean, std)  # 折内统计量，评估时必须用同一份
    return model


def main() -> int:
    d = dsmod.load(PROCESSED_DIR / "cwru_1168.npz")
    X, y, splits, recs = d["X"], d["y"].astype(np.int64), d["splits"], d["record_ids"]
    classes = [str(c) for c in d["classes"]]

    # 报告口径：CV 在训练集（818）上做，测试集（350）单独作最终评估
    tr = splits == "train"
    Xtr_all, ytr_all, gtr = X[tr], y[tr], recs[tr]
    print(f"CV 数据：{Xtr_all.shape[0]} 样本，来自 {len(set(gtr.tolist()))} 条记录，"
          f"{len(classes)} 类")
    print(f"模型参数量：{count_params(CNN1D(n_classes=len(classes))):,}\n")

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    print(f"{'折':>3} {'训练':>6} {'验证':>6} {'验证记录数':>10} {'准确率':>8} {'宏F1':>8}")
    print("-" * 52)

    oof_pred = np.full(Xtr_all.shape[0], -1, dtype=np.int64)
    for k, (itr, iva) in enumerate(sgkf.split(Xtr_all, ytr_all, groups=gtr), start=1):
        model = train_one(Xtr_all[itr], ytr_all[itr], len(classes), seed=SEED + k)
        mean, std = model._norm
        Xva = ((Xtr_all[iva] - mean) / (std + 1e-8)).astype(np.float32)
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(Xva)[:, None, :]).argmax(1).numpy()
        oof_pred[iva] = pred

        acc = accuracy_score(ytr_all[iva], pred)
        f1 = f1_score(ytr_all[iva], pred, average="macro")
        n_rec = len(set(gtr[iva].tolist()))
        folds.append({"fold": k, "n_train": int(itr.size), "n_val": int(iva.size),
                      "n_val_records": n_rec, "accuracy": float(acc), "macro_f1": float(f1),
                      "val_records": sorted(set(gtr[iva].tolist()))})
        print(f"{k:>3} {itr.size:>6} {iva.size:>6} {n_rec:>10} {acc:>8.4f} {f1:>8.4f}")

    accs = np.array([f["accuracy"] for f in folds])
    f1s = np.array([f["macro_f1"] for f in folds])
    oof_acc = accuracy_score(ytr_all, oof_pred)
    oof_f1 = f1_score(ytr_all, oof_pred, average="macro")

    print("-" * 52)
    print(f"{'均值':>3} {'':>6} {'':>6} {'':>10} {accs.mean():>8.4f} {f1s.mean():>8.4f}")
    print(f"{'标准差':>3} {'':>4} {'':>6} {'':>10} {accs.std(ddof=1):>8.4f} {f1s.std(ddof=1):>8.4f}")
    print(f"\n合并全部折的 OOF（out-of-fold）准确率 {oof_acc:.4f}，宏 F1 {oof_f1:.4f}")
    print("（OOF 比逐折均值更可信：每个样本恰好被预测一次，且其折的模型没见过它）")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "diagnosis_cv5.json"
    out.write_text(json.dumps({
        "n_splits": N_SPLITS, "epochs": EPOCHS, "seed": SEED,
        "n_train_pool": int(tr.sum()), "n_groups": len(set(gtr.tolist())),
        "folds": folds,
        "accuracy_mean": float(accs.mean()), "accuracy_std": float(accs.std(ddof=1)),
        "macro_f1_mean": float(f1s.mean()), "macro_f1_std": float(f1s.std(ddof=1)),
        "oof_accuracy": float(oof_acc), "oof_macro_f1": float(oof_f1),
        "note": "按记录分组划分；每折归一化统计量仅取自该折训练部分。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
