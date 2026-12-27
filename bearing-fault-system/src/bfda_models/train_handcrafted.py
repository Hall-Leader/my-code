"""手工特征路径的训练与落盘（决策 D16 + §I1 的实测结论）。

为什么要有这条路径：§I1 在同一批"换载荷"折上实测

    手工特征 RF    类型 0.9874   尺寸 **0.9770**
    端到端 CNN     类型 0.9853   尺寸 0.8738

**严重度（尺寸）判定上手工特征明显更强**，所以软件不能只带 CNN。
本脚本把两个 RF（类型 + 尺寸）连同特征标准化统计量一起落盘，
供 `bfda.inference.Diagnostician` 直接装载。

口径（与 §I1 一致，否则数字对不上）：
  * 特征 = `train_baselines.build_features` 的 18 维（时域 11 + 频域 7），全程因果；
  * 标准化统计量**只取自训练集**；
  * 尺寸 RF 只在故障样本上训练（Normal 没有尺寸，不喂假标签）；
  * `n_jobs=1`：沙箱禁止命名管道，多进程池会报 WinError 5（§I5）。

产出：
    models/diagnosis_rf.joblib           {"state": RF, "size": RF}
    models/handcrafted_features.json     特征名 + 标准化统计量 + 训练指标
用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.train_handcrafted
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from bfda.config import MODELS_DIR, REPORTS_DIR
from bfda.data.windows import SIZE_CLASSES, build_window_set, load_manifest
from bfda.labels import SIZE_NAMES, STATE_NAMES
from .train_baselines import FEATURE_NAMES, build_features


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--augment48k", action="store_true",
                    help="与 train_multitask 同一口径：48 kHz 抽取到 12 kHz 后并入训练池，"
                         "同源录制（同 类型/尺寸/载荷）自动留出")
    args = ap.parse_args()

    man = load_manifest()
    ws_tr = build_window_set(man, "train")
    ws_te = build_window_set(man, "test")
    print(f"train {ws_tr.n_records} 记录/{len(ws_tr)} 窗，test {ws_te.n_records} 记录/{len(ws_te)} 窗")

    f_tr, f_te = build_features(ws_tr.x), build_features(ws_te.x)
    y_state_tr, y_size_tr = ws_tr.y_state, ws_tr.y_size

    if args.augment48k:
        from bfda.data.cwru48k import iter_48k_records, read_48k_signal
        from bfda.labels import SIZE_NAMES, STATE_NAMES
        from .experiment_48k_augment import cut_windows_flat

        held48 = {(r["kind"], r["size_inch"], r["load_hp"]) for r in man["records"]
                  if r["split"] == "test" and r["kind"] != "Normal"}
        rec48 = [r for r in iter_48k_records()
                 if r.usable and (r.kind, r.size_inch, r.load) not in held48]
        clash = [(r.kind, r.size_inch, r.load) for r in rec48
                 if (r.kind, r.size_inch, r.load) in held48]
        if clash:
            raise AssertionError(f"48k 训练集里残留同源录制 {clash[:3]} —— 拒绝训练")

        f48, ys48, yz48 = [], [], []
        for r in rec48:
            w = cut_windows_flat(read_48k_signal(r))
            if w.shape[0] == 0:
                continue
            f48.append(build_features(w))
            ys48.append(np.full(w.shape[0], STATE_NAMES.index(r.state), dtype=np.int64))
            yz48.append(np.full(w.shape[0],
                                SIZE_NAMES.index(f"{r.size_inch:.3f} in") if r.size_inch else -1,
                                dtype=np.int64))
        n_add = int(sum(x.shape[0] for x in f48))
        f_tr = np.concatenate([f_tr, *f48])
        y_state_tr = np.concatenate([y_state_tr, *ys48])
        y_size_tr = np.concatenate([y_size_tr, *yz48])
        print(f"48k 增广：+{len(f48)} 条记录 / +{n_add} 窗 → 训练集 {f_tr.shape[0]} 行"
              f"（已排除 {len(held48)} 个与测试记录同源的 (类型,尺寸,载荷)）")

    mu = f_tr.mean(axis=0)
    sd = np.where(f_tr.std(axis=0) > 1e-12, f_tr.std(axis=0), 1.0)
    f_tr_n, f_te_n = (f_tr - mu) / sd, (f_te - mu) / sd

    # --- 类型 RF ---
    rf_state = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1)
    rf_state.fit(f_tr_n, y_state_tr)
    pred_te = rf_state.predict(f_te_n)
    state_acc = float(accuracy_score(ws_te.y_state, pred_te))
    state_f1 = float(f1_score(ws_te.y_state, pred_te, average="macro", zero_division=0))
    print(f"\n类型 RF：测试集准确率 {state_acc:.4f}，宏 F1 {state_f1:.4f}")

    # --- 尺寸 RF（只在故障样本上训练）---
    m_tr, m_te = y_size_tr >= 0, ws_te.y_size >= 0
    rf_size = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1)
    rf_size.fit(f_tr_n[m_tr], y_size_tr[m_tr])
    pred_z = rf_size.predict(f_te_n[m_te])
    size_acc = float(accuracy_score(ws_te.y_size[m_te], pred_z))
    size_f1 = float(f1_score(ws_te.y_size[m_te], pred_z, average="macro", zero_division=0))
    print(f"尺寸 RF：测试集准确率 {size_acc:.4f}，宏 F1 {size_f1:.4f}"
          f"（{int(m_te.sum())} 个故障窗）")

    # --- 逐记录（测试集只有 14 条，单条错判会让整集跳 7 个百分点，必须给明细）---
    per_record = []
    for i, rec in enumerate(ws_te.records):
        m = ws_te.record_id == i
        row = {"rel": rec["rel"], "kind": rec["kind"], "load_hp": rec["load_hp"],
               "n_windows": int(m.sum()),
               "state_acc": round(float((pred_te[m] == ws_te.y_state[m]).mean()), 4)}
        fm = m & m_te
        if fm.any():
            row["size_acc"] = round(float((rf_size.predict(f_te_n[fm]) == ws_te.y_size[fm]).mean()), 4)
        per_record.append(row)
    print("\n逐记录（按类型准确率升序，最差的在前）：")
    for r in sorted(per_record, key=lambda r: r["state_acc"]):
        flag = "  <-- 整条记错" if r["state_acc"] == 0 else ""
        print(f"  {r['rel']:42s} {r['kind']:6s} load={r['load_hp']} "
              f"窗{r['n_windows']:3d} 类型 {r['state_acc']:.3f}{flag}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"state": rf_state, "size": rf_size}, MODELS_DIR / "diagnosis_rf.joblib")
    meta = {
        "feature_names": FEATURE_NAMES,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "state_classes": [str(c) for c in rf_state.classes_],
        "size_classes": [str(c) for c in rf_size.classes_],
        "train": {"n_records": ws_tr.n_records, "n_windows": len(ws_tr),
                  # 实际训练行数（开启 48k 增广后 > n_windows）——
                  # "模型管理"页要据此说明训练池口径，别把 12k 的窗口数当成全部
                  "n_rows_used": int(f_tr.shape[0])},
        "augment_48k": bool(args.augment48k),
        "test": {"n_records": ws_te.n_records, "n_windows": len(ws_te),
                 "state_acc": round(state_acc, 4), "state_macro_f1": round(state_f1, 4),
                 "size_acc": round(size_acc, 4), "size_macro_f1": round(size_f1, 4)},
        "state_report": classification_report(
            ws_te.y_state, pred_te, labels=list(range(len(STATE_NAMES))),
            target_names=list(STATE_NAMES), zero_division=0, output_dict=True),
        "size_report": classification_report(
            ws_te.y_size[m_te], pred_z, labels=list(range(len(SIZE_NAMES))),
            target_names=list(SIZE_NAMES), zero_division=0, output_dict=True),
        "per_record": per_record,
        "note": "RF 的类别标签是字符串（与 STATE_NAMES/SIZE_NAMES 对应）；"
                "标准化统计量只取自训练集，推理必须复用。",
    }
    (MODELS_DIR / "handcrafted_features.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORTS_DIR / "diagnosis_handcrafted.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{MODELS_DIR / 'diagnosis_rf.joblib'}")
    print(f"写出：{MODELS_DIR / 'handcrafted_features.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
