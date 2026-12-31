"""双头诊断模型训练与评估（决策 D15 数据集 + D16 模型）。

评估口径（报告 §4.4 + 决策 D15 的纪律）：
  * **按记录分组**：同一记录的所有窗口只出现在一个集合，测试集与训练集无同源重叠；
  * 归一化统计量**只取自训练集**，测试集与推理期复用同一组（否则就是数据泄漏）；
  * 除整体准确率/宏 F1 外，必须给**逐记录**结果 —— 测试集只有 14 条记录，
    单条记录错判会让整集准确率跳约 7 个百分点，只报一个总数等于藏信息；
  * 类型与尺寸两个头分别评，尺寸头只在故障样本上评（Normal 无尺寸，掩掉）。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.train_multitask --epochs 60
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.train_multitask --epochs 60 --cv
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from bfda.config import MODELS_DIR, REPORTS_DIR
from bfda.data.windows import SIZE_CLASSES, build_window_set, load_manifest, subset_by_records
from .eval_consistency import state_eval_block
from .multitask import N_SIZE, N_STATE, SIZE_NAMES, STATE_NAMES, CNN1DMultiHead, count_params

SEED = 42


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    width: int = 32
    dropout: float = 0.3
    size_loss_weight: float = 1.0
    seed: int = SEED


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """类频倒数加权（报告 §1.2 提到的类别不平衡）。缺类给 0 权重。"""

    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.zeros(n_classes, dtype=np.float64)
    present = counts > 0
    w[present] = counts[present].sum() / (present.sum() * counts[present])
    return torch.tensor(w, dtype=torch.float32)


def train_one(cfg: TrainConfig, x_tr: np.ndarray, y_state: np.ndarray, y_size: np.ndarray,
              x_va: np.ndarray, y_state_va: np.ndarray, y_size_va: np.ndarray,
              verbose: bool = True) -> tuple[CNN1DMultiHead, dict]:
    """训练一轮（可选验证），返回模型与训练曲线。"""

    set_seed(cfg.seed)
    model = CNN1DMultiHead(width=cfg.width, dropout=cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    w_state = class_weights(y_state, N_STATE)
    w_size = class_weights(y_size[y_size >= 0], N_SIZE) if (y_size >= 0).any() else torch.ones(N_SIZE)

    xt = torch.from_numpy(x_tr)
    ys = torch.from_numpy(y_state)
    yz = torch.from_numpy(y_size)
    size_mask = yz >= 0

    n = xt.shape[0]
    hist: dict[str, list[float]] = {"loss": [], "val_state_acc": [], "val_size_acc": []}
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            ls, lz = model(xt[idx])
            loss = nn.functional.cross_entropy(ls, ys[idx], weight=w_state)
            m = size_mask[idx]
            if m.any():
                loss = loss + cfg.size_loss_weight * nn.functional.cross_entropy(lz[m], yz[idx][m], weight=w_size)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * idx.numel()
        sched.step()
        hist["loss"].append(total / n)

        if x_va.shape[0]:
            model.eval()
            with torch.no_grad():
                ls, lz = model(torch.from_numpy(x_va))
            hist["val_state_acc"].append(float((ls.argmax(1).numpy() == y_state_va).mean()))
            m = y_size_va >= 0
            if m.any():
                hist["val_size_acc"].append(float((lz.argmax(1).numpy()[m] == y_size_va[m]).mean()))
        if verbose and ((ep + 1) % 10 == 0 or ep == 0):
            extra = f" val_state_acc={hist['val_state_acc'][-1]:.4f}" if hist["val_state_acc"] else ""
            print(f"    epoch {ep + 1:3d}  loss={hist['loss'][-1]:.4f}{extra}")
    return model, hist


@torch.no_grad()
def predict(model: CNN1DMultiHead, x: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    sp, zp = [], []
    for i in range(0, x.shape[0], batch):
        ls, lz = model(torch.from_numpy(x[i:i + batch]))
        sp.append(torch.softmax(ls, -1).numpy())
        zp.append(torch.softmax(lz, -1).numpy())
    return np.concatenate(sp), np.concatenate(zp)


def evaluate(ws, probs_state: np.ndarray, probs_size: np.ndarray) -> dict:
    """整体 + 逐记录两层评估。"""

    pred_state = probs_state.argmax(1)
    # —— 类别分布与混淆矩阵一律由 y_true 派生，并强制自洽 ——
    _state = state_eval_block(ws.y_state, pred_state, N_STATE, STATE_NAMES)
    out: dict = {
        "n_windows": int(len(pred_state)),
        "n_records": int(ws.n_records),
        "state": {
            "accuracy": round(float(accuracy_score(ws.y_state, pred_state)), 4),
            "macro_f1": round(float(f1_score(ws.y_state, pred_state, average="macro", zero_division=0)), 4),
            "confusion": confusion_matrix(ws.y_state, pred_state, labels=list(range(N_STATE))).tolist(),
            "labels": list(STATE_NAMES),
            "per_class": classification_report(
                ws.y_state, pred_state, labels=list(range(N_STATE)),
                target_names=list(STATE_NAMES), zero_division=0, output_dict=True),
        },
    }
    # 论文 1.1 的测试集构成只能取 class_counts_true；
    # class_counts_pred 仅供对照，confusion_axes 写明行列含义防止读反。
    # accuracy / labels 一并改由 _state 提供，避免同一指标出现两条计算路径。
    out["state"].update({
        "labels": _state["labels"],
        "confusion": _state["confusion"],
        "confusion_axes": _state["confusion_axes"],
        "class_counts_true": _state["class_counts_true"],
        "class_counts_pred": _state["class_counts_pred"],
        "n_windows": _state["n_windows"],
        "n_correct": _state["n_correct"],
        "accuracy": _state["accuracy"],
    })
    fault = ws.y_size >= 0
    pred_size = probs_size.argmax(1)
    if fault.any():
        out["size"] = {
            "n_windows": int(fault.sum()),
            "accuracy": round(float(accuracy_score(ws.y_size[fault], pred_size[fault])), 4),
            "macro_f1": round(float(f1_score(ws.y_size[fault], pred_size[fault],
                                             average="macro", zero_division=0)), 4),
            "confusion": confusion_matrix(ws.y_size[fault], pred_size[fault],
                                          labels=list(range(N_SIZE))).tolist(),
            "labels": list(SIZE_NAMES),
        }
        # 只在"类型也判对"的样本上评尺寸 —— 否则尺寸错误被类型错误掩盖
        both = fault & (pred_state == ws.y_state)
        if both.any():
            out["size_given_correct_state"] = {
                "n_windows": int(both.sum()),
                "accuracy": round(float(accuracy_score(ws.y_size[both], pred_size[both])), 4),
            }

    per_rec = []
    for i, rec in enumerate(ws.records):
        m = ws.record_id == i
        s_acc = float((pred_state[m] == ws.y_state[m]).mean())
        row = {
            "rel": rec["rel"], "kind": rec["kind"], "size_inch": rec["size_inch"],
            "load_hp": rec["load_hp"], "n_windows": int(m.sum()),
            "state_acc": round(s_acc, 4),
            "state_true": STATE_NAMES[int(ws.y_state[m][0])],
            "state_pred_top1": STATE_NAMES[int(np.bincount(pred_state[m],
                                                            minlength=N_STATE).argmax())],
        }
        fm = m & fault
        if fm.any():
            row["size_acc"] = round(float((pred_size[fm] == ws.y_size[fm]).mean()), 4)
            row["size_true"] = SIZE_NAMES[int(ws.y_size[fm][0])]
        per_rec.append(row)
    out["per_record"] = per_rec

    by_kind: dict[str, dict] = {}
    for row in per_rec:
        k = row["kind"]
        by_kind.setdefault(k, {"records": 0, "windows": 0, "correct": 0})
        by_kind[k]["records"] += 1
        by_kind[k]["windows"] += row["n_windows"]
        by_kind[k]["correct"] += round(row["state_acc"] * row["n_windows"])
    for k, v in by_kind.items():
        v["window_acc"] = round(v["correct"] / v["windows"], 4) if v["windows"] else None
    out["by_kind"] = by_kind
    return out


def cv_grouped(ws, cfg: TrainConfig, manifest: dict, k: int = 3) -> dict:
    """**按记录分组**的确定性轮转交叉验证（报告 §4.4 的硬要求，实现见 D15/H6）。

    为什么不用 `StratifiedGroupKFold`：
        初版用它时，折 2 把**滚动体的三个尺寸（0.007/0.014/0.021）同时留出**，
        该折尺寸准确率掉到 0.6767 —— 不是模型不行，是划分让"滚动体尺寸"这一维
        在训练池里完全缺席。改用确定性轮转后，每折在每个 (类型,尺寸) 单元上都有
        1 条验证记录，杜绝这类"整维缺席"。
    """

    from bfda.data.inventory import RecordMeta, iter_12k_de_records, kfold_in_pool

    rel_to_meta = {r.rel: r for r in iter_12k_de_records()}
    pool = [rel_to_meta[r["rel"]] for r in ws.records]
    folds_spec = kfold_in_pool(pool, k)

    folds = []
    for fi, (tr_meta, va_meta) in enumerate(folds_spec, start=1):
        tr_rel = {m.rel for m in tr_meta}
        va_rel = {m.rel for m in va_meta}
        # 注意：这里是**记录级**掩码，必须用 subset_by_records 展开成窗口级，
        # 否则 np.flatnonzero 会把记录下标当成窗口下标，静默截断数据集（H6 的坑）。
        tr_ws = subset_by_records(ws, np.array([r["rel"] in tr_rel for r in ws.records]))
        va_ws = subset_by_records(ws, np.array([r["rel"] in va_rel for r in ws.records]))
        if tr_ws.n_records != len(tr_meta) or va_ws.n_records != len(va_meta):
            raise AssertionError(
                f"折 {fi}: 子集记录数（train {tr_ws.n_records} / val {va_ws.n_records}）"
                f"与折规格（{len(tr_meta)} / {len(va_meta)}）不一致"
            )
        mean, std = tr_ws.zscore_stats()
        model, _ = train_one(cfg, tr_ws.normalized(mean, std), tr_ws.y_state, tr_ws.y_size,
                             va_ws.normalized(mean, std), va_ws.y_state, va_ws.y_size,
                             verbose=False)
        ps, pz = predict(model, va_ws.normalized(mean, std))
        ev = evaluate(va_ws, ps, pz)
        cells = sorted({(r["kind"], r["size_inch"]) for r in va_ws.records},
                       key=lambda c: (c[0], -1.0 if c[1] is None else c[1]))
        folds.append({
            "fold": fi,
            "n_train_records": tr_ws.n_records, "n_val_records": va_ws.n_records,
            "n_train_windows": len(tr_ws), "n_val_windows": len(va_ws),
            "val_cells_covered": [f"{k}@{s}" for k, s in cells],
            "n_val_cells": len(cells),
            "val_records": [r["rel"] for r in va_ws.records],
            "state_accuracy": ev["state"]["accuracy"], "state_macro_f1": ev["state"]["macro_f1"],
            "size_accuracy": ev.get("size", {}).get("accuracy"),
            "size_n_windows": ev.get("size", {}).get("n_windows"),
        })
        print(f"  折 {fi}: 训练 {tr_ws.n_records} 记录/{len(tr_ws)} 窗  "
              f"验证 {va_ws.n_records} 记录/{len(va_ws)} 窗（覆盖 {len(cells)} 个单元）  "
              f"state_acc={ev['state']['accuracy']:.4f} "
              f"size_acc={ev.get('size', {}).get('accuracy')}")

    accs = [f["state_accuracy"] for f in folds]
    sizes = [f["size_accuracy"] for f in folds if f["size_accuracy"] is not None]
    # 把各折的窗口数加权平均 —— 否则一个 6 条记录的折和 10 条记录的折被当成同等重要
    w = np.array([f["n_val_windows"] for f in folds], dtype=np.float64)
    acc_w = np.array(accs, dtype=np.float64)
    return {
        "n_splits": k,
        "scheme": "确定性轮转（每折在每个 (类型,尺寸) 单元上留 1 条验证记录）",
        "group": "record",
        "folds": folds,
        "state_accuracy_mean": round(float(np.mean(acc_w)), 4),
        "state_accuracy_std": round(float(np.std(acc_w)), 4),
        "state_accuracy_weighted": round(float(np.average(acc_w, weights=w)), 4),
        "size_accuracy_mean": round(float(np.mean(sizes)), 4) if sizes else None,
        "size_accuracy_std": round(float(np.std(sizes)), 4) if sizes else None,
    }


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--cv", action="store_true", help="对训练池做 5 折分组交叉验证")
    ap.add_argument("--augment48k", action="store_true",
                    help="把 48 kHz 驱动端数据抽取到 12 kHz 后并入训练池。"
                         "同源录制（同 类型/尺寸/载荷）自动留出，避免把测试记录喂进训练。"
                         "依据见 reports/ball007_targeted_fix.json（尺寸准确率 0.9815→0.9921，"
                         "Ball×0.007 记录 0.7586→1.0000）")
    ap.add_argument("--out", default="diagnosis_multitask.json")
    args = ap.parse_args()

    cfg = TrainConfig(epochs=args.epochs)
    manifest = load_manifest()
    print(f"清单：主集 {manifest['counts']['main_records']} 条 / "
          f"{manifest['counts']['main_windows']} 窗口，"
          f"train {manifest['counts']['train_records']} / test {manifest['counts']['test_records']}")

    ws_tr = build_window_set(manifest, "train")
    ws_te = build_window_set(manifest, "test")
    print("train:", ws_tr.describe())
    print("test :", ws_te.describe())

    # ★ 归一化统计量**只取自 12k 训练集**，即使开了 48k 增广也不变。
    #   理由：推理时来的是 12k 数据，用 12k 的统计量最匹配；
    #   而且固定单一来源的 (mean, std) 让三种方案的比较不受预处理差异干扰。
    mean, std = ws_tr.zscore_stats()
    x_tr, x_te = ws_tr.normalized(mean, std), ws_te.normalized(mean, std)
    print(f"归一化统计量（只取自训练集）：mean={mean:.6f} std={std:.6f}")

    if args.augment48k:
        from bfda.data.cwru48k import iter_48k_records
        from bfda.data.inventory import iter_12k_de_records
        from .experiment_48k_augment import cut_windows_flat, stats_of
        from bfda.labels import SIZE_NAMES, STATE_NAMES

        te_rels = {r["rel"] for r in manifest["records"] if r["split"] == "test"}
        held48 = {(r["kind"], r["size_inch"], r["load_hp"]) for r in manifest["records"]
                  if r["split"] == "test" and r["kind"] != "Normal"}
        rec48 = [r for r in iter_48k_records()
                 if r.usable and (r.kind, r.size_inch, r.load) not in held48]
        # 自检：48k 训练记录不能与测试记录同源
        clash = [(r.kind, r.size_inch, r.load) for r in rec48
                 if (r.kind, r.size_inch, r.load) in held48]
        if clash:
            raise AssertionError(f"48k 训练集里残留同源录制 {clash[:3]} —— 会污染评估，拒绝训练")

        from bfda.data.cwru48k import read_48k_signal
        xs48, ys48, yz48 = [], [], []
        for r in rec48:
            w = cut_windows_flat(read_48k_signal(r))
            if w.shape[0] == 0:
                continue
            xs48.append(w)
            ys48.append(np.full(w.shape[0], STATE_NAMES.index(r.state), dtype=np.int64))
            yz48.append(np.full(w.shape[0],
                                SIZE_NAMES.index(f"{r.size_inch:.3f} in") if r.size_inch else -1,
                                dtype=np.int64))
        x48 = np.concatenate(xs48)
        x48 = ((x48 - mean) / std).astype(np.float32)
        x_tr = np.concatenate([x_tr, x48])
        y_state_tr = np.concatenate([ws_tr.y_state, *ys48])
        y_size_tr = np.concatenate([ws_tr.y_size, *yz48])
        aug_stats = {"records": sum(1 for _ in xs48), "windows": int(x48.shape[0]),
                     "excluded": len(held48)}
        print(f"48k 增广：+{aug_stats['records']} 条记录 / +{x48.shape[0]} 窗 → 训练集 {x_tr.shape[0]} 窗"
              f"（已排除 {len(held48)} 个与测试记录同源的 (类型,尺寸,载荷) 组合）")
    else:
        y_state_tr, y_size_tr = ws_tr.y_state, ws_tr.y_size
        aug_stats: dict = {}

    # ★ 监控集必须来自**训练池**，不能用测试集（A4）。
    #   `train_one` 的验证参数只用于记录曲线（无早停、不参与选权重），
    #   所以不影响模型合法性；但报告里会出现一条“验证曲线”而它实际是测试曲线，
    #   读者会以为模型选择用了测试集。
    #   做法：按**记录**隔 10 条取 1 条作监控集（按记录切而不是按窗口，
    #   避免同一记录相邻窗口几乎相同带来的乐观偏差）。
    _rec_ids = np.unique(ws_tr.record_id)
    _mon_recs = set(_rec_ids[::10].tolist()) if _rec_ids.size >= 10 else set()
    _mon_mask = np.isin(ws_tr.record_id, list(_mon_recs)) if _mon_recs else np.zeros(len(ws_tr), bool)
    if _mon_mask.sum() >= 40:
        x_mon = ws_tr.normalized(mean, std)[_mon_mask]
        ys_mon, yz_mon = ws_tr.y_state[_mon_mask], ws_tr.y_size[_mon_mask]
        mon_desc = f"监控集：训练池按记录隔 10 取 1（{int(_mon_mask.sum())} 窗）"
    else:
        x_mon = np.zeros((0, 1, WINDOW), dtype=np.float32)
        ys_mon = np.zeros(0, dtype=np.int64)
        yz_mon = np.zeros(0, dtype=np.int64)
        mon_desc = "监控集：样本不足，本次不记录验证曲线"
    print(mon_desc)

    t0 = time.time()
    model, hist = train_one(cfg, x_tr, y_state_tr, y_size_tr, x_mon, ys_mon, yz_mon)
    ps, pz = predict(model, x_te)
    ev = evaluate(ws_te, ps, pz)
    print(f"\n训练完成：{time.time() - t0:.1f} s，参数量 {count_params(model):,}")
    print(f"测试集（{ev['n_records']} 条记录 / {ev['n_windows']} 窗口）"
          f"  类型准确率 {ev['state']['accuracy']:.4f}  宏F1 {ev['state']['macro_f1']:.4f}")
    if "size" in ev:
        print(f"                              尺寸准确率 {ev['size']['accuracy']:.4f}"
              f"（{ev['size']['n_windows']} 个故障窗）"
              f"  类型判对时 {ev.get('size_given_correct_state', {}).get('accuracy')}")
    print("\n逐记录结果：")
    for r in sorted(ev["per_record"], key=lambda r: r["state_acc"]):
        flag = "  <-- 整条记错" if r["state_acc"] == 0 else ""
        print(f"  {r['rel']:40s} {r['kind']:6s} load={r['load_hp']} "
              f"窗{r['n_windows']:3d} 类型acc={r['state_acc']:.3f}{flag}")

    result: dict = {"config": asdict(cfg), "normalization": {"mean": mean, "std": std},
                    "test": ev, "history": {k: [round(v, 6) for v in vs] for k, vs in hist.items()}}

    # 记录训练池构成 —— "模型管理"页要用它把口径写清楚。
    # 尤其是：**CV 只在 12k 训练池上轮转，不含 48k 增广**；而测试集是 12k 原生测试集。
    # 不写清楚就会出现"CV 数字与测试集数字并排显示、却是两种口径"的误导。
    result["augment_48k"] = {
        "enabled": bool(args.augment48k),
        "baseline_records": ws_tr.n_records, "baseline_windows": int(len(ws_tr)),
        "added_records": int(aug_stats.get("records", 0)),
        "added_windows": int(aug_stats.get("windows", 0)),
        "total_windows": int(x_tr.shape[0]),
        "excluded_source_cells": int(aug_stats.get("excluded", 0)),
        "note": ("48 kHz 驱动端数据经 4 点抗混叠滑动平均抽取到 12 kHz 后并入训练池；"
                 "同 (类型,尺寸,载荷) 的录制与对应测试记录一起留出，避免训练污染；"
                 "**评估仍以 12 kHz 原生测试集为准**"),
    } if args.augment48k else {"enabled": False,
                               "baseline_records": ws_tr.n_records,
                               "baseline_windows": int(len(ws_tr)),
                               "total_windows": int(x_tr.shape[0])}

    if args.cv:
        print(f"\n确定性轮转交叉验证（训练池 {ws_tr.n_records} 条记录，每折在每个单元留 1 条）...")
        cvres = cv_grouped(ws_tr, cfg, manifest)
        cvres["scope"] = "12k 训练池（不含 48k 增广）"
        result["cv_train_pool"] = cvres

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / args.out
    rp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    ckpt = MODELS_DIR / "cnn1d_multitask.pt"
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg),
                "norm": {"mean": mean, "std": std},
                "state_names": STATE_NAMES, "size_names": SIZE_NAMES,
                "size_classes": list(SIZE_CLASSES)}, ckpt)
    print(f"\n写出：{rp}")
    print(f"写出：{ckpt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
