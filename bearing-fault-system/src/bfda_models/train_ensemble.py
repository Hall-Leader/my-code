"""方法对照三选一：端到端 CNN / 手工特征 RF / 概率平均集成。

动机（H7）：换载荷条件下 RF 的类型 0.9879、尺寸 **0.9779**，而 CNN 尺寸只有 0.8754。
两者证据来源不同（原始波形 vs 18 维手工特征），错误模式大概率不重合 ——
所以"概率平均"值得一测。**本脚本给数字，不预设集成一定更好。**

评估条件（两种都报，不挑好看的）：
  A. 固定测试集（D15 的 14 条记录 / 496 窗）
  B. 确定性轮转折（换载荷，每折在每个 (类型,尺寸) 单元留 1 条）

集成方式：`p = 0.5 * softmax(CNN) + 0.5 * RF.predict_proba`，类型与尺寸两个头分别做。
CNN 在每个条件下**重新训练**（不加载已保存权重），避免"用测试集调过的模型"来评测试集。

产出：reports/ensemble_comparison.json
用法：PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.train_ensemble
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from bfda.config import REPORTS_DIR
from bfda.data.inventory import iter_12k_de_records, kfold_in_pool
from bfda.data.windows import build_window_set, load_manifest, subset_by_records
from .multitask import N_SIZE, N_STATE
from .train_baselines import build_features
from .train_multitask import TrainConfig, predict, train_one


def _metrics(pred_state, y_state, pred_size_fault, y_size, fault) -> dict:
    """pred_size_fault 只覆盖**故障窗**（与 y_size[fault] 等长）。"""

    out = {"state_acc": round(float((pred_state == y_state).mean()), 4)}
    if fault.any():
        if pred_size_fault is None or pred_size_fault.shape[0] != int(fault.sum()):
            raise ValueError(
                f"尺寸预测长度 {None if pred_size_fault is None else pred_size_fault.shape[0]} "
                f"与故障窗数 {int(fault.sum())} 不符"
            )
        out["size_acc"] = round(float((pred_size_fault == y_size[fault]).mean()), 4)
    return out


def run_condition(name: str, tr, va, cfg: TrainConfig) -> dict:
    """在一个 (训练集, 验证集) 条件上跑三种方法。"""

    # --- CNN ---
    mean, std = tr.x.mean(), tr.x.std()
    model, _ = train_one(cfg, tr.normalized(mean, std), tr.y_state, tr.y_size,
                         va.normalized(mean, std), va.y_state, va.y_size, verbose=False)
    cnn_s, cnn_z = predict(model, va.normalized(mean, std))

    # --- RF ---
    f_tr, f_va = build_features(tr.x), build_features(va.x)
    mu, sd = f_tr.mean(axis=0), np.where(f_tr.std(axis=0) > 1e-12, f_tr.std(axis=0), 1.0)
    f_tr_n, f_va_n = (f_tr - mu) / sd, (f_va - mu) / sd
    rf_s = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1).fit(f_tr_n, tr.y_state)
    rf_s_p = rf_s.predict_proba(f_va_n)
    fault_tr = tr.y_size >= 0
    fault_va = va.y_size >= 0
    rf_z_p = None
    if fault_tr.any() and fault_va.any():
        rf_z = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1).fit(
            f_tr_n[fault_tr], tr.y_size[fault_tr])
        rf_z_p = rf_z.predict_proba(f_va_n[fault_va])

    # --- 集成（概率平均；RF 缺类时按 CNN 的类别顺序补零） ---
    def align(probs: np.ndarray, model_classes: np.ndarray, n: int) -> np.ndarray:
        full = np.zeros((probs.shape[0], n), dtype=np.float64)
        for j, c in enumerate(model_classes):
            full[:, int(c)] = probs[:, j]
        s = full.sum(axis=1, keepdims=True)
        return np.divide(full, np.where(s > 0, s, 1.0))

    cnn_s_al = align(cnn_s, np.arange(N_STATE), N_STATE)
    rf_s_al = align(rf_s_p, rf_s.classes_, N_STATE)
    ens_s = 0.5 * cnn_s_al + 0.5 * rf_s_al

    res: dict = {"condition": name, "n_val_windows": int(len(va)), "n_val_records": va.n_records}
    res["cnn"] = _metrics(cnn_s.argmax(1), va.y_state,
                          cnn_z[fault_va].argmax(1) if fault_va.any() else None,
                          va.y_size, fault_va)
    res["rf"] = _metrics(rf_s.predict(f_va_n), va.y_state,
                         rf_z_p.argmax(1) if rf_z_p is not None else None,
                         va.y_size, fault_va)
    res["ensemble"] = _metrics(ens_s.argmax(1), va.y_state,
                               cnn_z[fault_va].argmax(1) if fault_va.any() else None,
                               va.y_size, fault_va)
    if rf_z_p is not None and fault_va.any():
        cnn_z_al = align(cnn_z[fault_va], np.arange(N_SIZE), N_SIZE)
        rf_z_al = align(rf_z_p, rf_z.classes_, N_SIZE)
        ens_z = 0.5 * cnn_z_al + 0.5 * rf_z_al
        res["ensemble"]["size_acc"] = round(float((ens_z.argmax(1) == va.y_size[fault_va]).mean()), 4)
    print(f"[{name}] 验证 {va.n_records} 记录/{len(va)} 窗")
    for key in ("cnn", "rf", "ensemble"):
        m = res[key]
        print(f"    {key:9s} 类型 {m['state_acc']:.4f}   尺寸 {m.get('size_acc')}")
    return res


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = TrainConfig(epochs=60)
    man = load_manifest()
    ws_tr = build_window_set(man, "train")
    ws_te = build_window_set(man, "test")

    results = {"config": asdict(cfg), "fixed_test": run_condition("固定测试集", ws_tr, ws_te, cfg),
               "rotation_folds": []}

    meta = {r.rel: r for r in iter_12k_de_records()}
    pool = [meta[r["rel"]] for r in ws_tr.records]
    for fi, (tr_meta, va_meta) in enumerate(kfold_in_pool(pool, 3), start=1):
        tr_rel = {m.rel for m in tr_meta}
        va_rel = {m.rel for m in va_meta}
        a = subset_by_records(ws_tr, np.array([r["rel"] in tr_rel for r in ws_tr.records]))
        b = subset_by_records(ws_tr, np.array([r["rel"] in va_rel for r in ws_tr.records]))
        r = run_condition(f"轮转折 {fi}（换载荷）", a, b, cfg)
        r["fold"] = fi
        r["val_loads"] = sorted(Counter(b.y_load.tolist()).keys())
        results["rotation_folds"].append(r)

    print("\n换载荷条件均值：")
    summary = {}
    for key in ("cnn", "rf", "ensemble"):
        # 按窗口数加权，避免小折被当同等重要
        w = np.array([f["n_val_windows"] for f in results["rotation_folds"]], dtype=float)
        st = np.array([f[key]["state_acc"] for f in results["rotation_folds"]])
        sz = np.array([f[key].get("size_acc", np.nan) for f in results["rotation_folds"]], dtype=float)
        ok = ~np.isnan(sz)
        summary[key] = {
            "state_acc_weighted": round(float(np.average(st, weights=w)), 4),
            "state_acc_mean": round(float(st.mean()), 4),
            "size_acc_weighted": round(float(np.average(sz[ok], weights=w[ok])), 4) if ok.any() else None,
        }
        print(f"    {key:9s} 类型 {summary[key]['state_acc_weighted']:.4f}   "
              f"尺寸 {summary[key]['size_acc_weighted']}")
    results["rotation_summary"] = summary

    best_state = max(summary, key=lambda k: summary[k]["state_acc_weighted"])
    best_size = max((k for k in summary if summary[k]["size_acc_weighted"] is not None),
                    key=lambda k: summary[k]["size_acc_weighted"])
    verdict = (f"换载荷条件下：类型最优 = {best_state}，尺寸最优 = {best_size}。"
               + ("集成在两项上都胜出 ⇒ 软件默认走集成（CNN 与 RF 双路推理后平均）。"
                  if best_state == "ensemble" and best_size == "ensemble" else
                  "集成并非全面最优 ⇒ 软件按分项选择，并在界面注明各方法的适用条件。"))
    results["verdict"] = verdict
    print("\n" + verdict)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / "ensemble_comparison.json"
    rp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
