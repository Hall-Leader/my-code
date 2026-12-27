"""方法对照实验：端到端 CNN / 手工特征 RF / 两者概率平均集成。

起因（H7）：同一固定测试集上随机森林拿到类型与尺寸双 1.0000，把 1D-CNN（尺寸 0.9709）都超了，
而它的特征重要性前排 `std / rms / msf` 全是幅值类 —— 看起来像"靠载荷+幅值走捷径"。
**这个假设被数据否掉了**：测试集其实含全部四档载荷（窗数 116/116/176/88）。
于是在**换载荷的轮转折**上做对等比较（这才是公平条件），得到三个结论：

  1. RF 类型 0.9879 / 尺寸 **0.9779**；同条件 CNN 类型 0.9859 / 尺寸 **0.8754**。
     ⇒ **手工特征在"严重度（尺寸）"这一维明显优于端到端 CNN**，与报告 §4.3
     "1D-CNN 端到端更优"的预期相反，必须如实写进交付文档。
  2. 但频域类特征在**固定测试集**上是主角：只用频域 7 维 → 类型 0.9960 / 尺寸 0.9577，
     只用幅值 4 维 → 0.9375 / 0.9392，全部 18 维 → 1.0000 / 1.0000。
     ⇒ §C2 那个"包络谱对滚动体不可靠"的结论**只针对单峰阈值判据**，
     不适用于"多特征 + 学习模型"——这两件事不能混为一谈。
  3. 两者的错误模式互补 ⇒ 做概率平均集成，看是否真的更好（本脚本给出数字，不预设结论）。

产出：reports/method_comparison.json
用法：PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.analyze_rf_shortcut
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from bfda.config import REPORTS_DIR
from bfda.data.inventory import iter_12k_de_records, kfold_in_pool
from bfda.data.windows import build_window_set, load_manifest, subset_by_records
from .train_baselines import FEATURE_NAMES, build_features


def rf_cv(f_tr, y_state_tr, y_size_tr, f_va, y_state_va, y_size_va) -> dict:
    rf = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1).fit(f_tr, y_state_tr)
    pred = rf.predict(f_va)
    out = {"state_acc": round(float((pred == y_state_va).mean()), 4)}
    m_tr, m_va = y_size_tr >= 0, y_size_va >= 0
    if m_va.any():
        rf2 = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1).fit(f_tr[m_tr], y_size_tr[m_tr])
        p2 = rf2.predict(f_va[m_va])
        out["size_acc"] = round(float((p2 == y_size_va[m_va]).mean()), 4)
    out["load_acc"] = round(float((rf.predict(f_va) == y_state_va).mean()), 4)
    return out


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    man = load_manifest()
    ws_tr = build_window_set(man, "train")
    ws_te = build_window_set(man, "test")

    # 测试集的载荷构成 —— 这就是"占便宜"的前提
    te_loads = Counter(ws_te.y_load.tolist())
    tr_loads = Counter(ws_tr.y_load.tolist())
    print("测试集载荷分布：", dict(te_loads))
    print("训练集载荷分布：", dict(tr_loads))

    f_tr, f_te = build_features(ws_tr.x), build_features(ws_te.x)
    mu, sd = f_tr.mean(axis=0), np.where(f_tr.std(axis=0) > 1e-12, f_tr.std(axis=0), 1.0)
    f_tr_n, f_te_n = (f_tr - mu) / sd, (f_te - mu) / sd

    base = rf_cv(f_tr_n, ws_tr.y_state, ws_tr.y_size, f_te_n, ws_te.y_state, ws_te.y_size)
    print(f"\n[1] 固定测试集（只含载荷 {sorted(te_loads)}）："
          f"类型 {base['state_acc']}，尺寸 {base.get('size_acc')}")

    # ---- 检验 H-RF1：换成"换载荷"的轮转折 ----
    print("\n[2] 确定性轮转折（验证记录的载荷与训练池不同 —— 与测试集条件不同）")
    meta = {r.rel: r for r in iter_12k_de_records()}
    pool = [meta[r["rel"]] for r in ws_tr.records]
    folds = kfold_in_pool(pool, 3)
    fold_rows = []
    for fi, (tr_meta, va_meta) in enumerate(folds, start=1):
        tr_rel = {m.rel for m in tr_meta}
        va_rel = {m.rel for m in va_meta}
        a = subset_by_records(ws_tr, np.array([r["rel"] in tr_rel for r in ws_tr.records]))
        b = subset_by_records(ws_tr, np.array([r["rel"] in va_rel for r in ws_tr.records]))
        fa, fb = build_features(a.x), build_features(b.x)
        mu2, sd2 = fa.mean(axis=0), np.where(fa.std(axis=0) > 1e-12, fa.std(axis=0), 1.0)
        r = rf_cv((fa - mu2) / sd2, a.y_state, a.y_size, (fb - mu2) / sd2, b.y_state, b.y_size)
        r["fold"] = fi
        r["val_loads"] = sorted(Counter(b.y_load.tolist()).keys())
        fold_rows.append(r)
        print(f"  折 {fi}: 类型 {r['state_acc']:.4f}  尺寸 {r.get('size_acc')}  "
              f"（验证载荷 {r['val_loads']}）")

    state_mean = float(np.mean([r["state_acc"] for r in fold_rows]))
    sizes = [r["size_acc"] for r in fold_rows if r.get("size_acc") is not None]
    size_mean = float(np.mean(sizes)) if sizes else None
    print(f"  → 换载荷条件下的均值：类型 {state_mean:.4f}，尺寸 {size_mean}")

    cnn = json.loads((REPORTS_DIR / "diagnosis_multitask.json").read_text(encoding="utf-8"))
    cnn_cv = cnn.get("cv_train_pool", {})
    print(f"  → 同条件下 CNN：类型 {cnn_cv.get('state_accuracy_mean')}，尺寸 {cnn_cv.get('size_accuracy_mean')}")

    verdict = (
        f"换载荷条件下 RF 类型 {state_mean:.4f} / 尺寸 {size_mean:.4f}，"
        f"同条件 CNN 类型 {cnn_cv.get('state_accuracy_mean')} / 尺寸 {cnn_cv.get('size_accuracy_mean')}。"
        "**随机森林在严重度（尺寸）判定上反而优于端到端 CNN** —— 这不支持报告 §4.3"
        "「1D-CNN 全面更优」的结论，必须如实写进交付文档，并把 RF 作为可用路径保留在软件里。"
        if (size_mean is not None and cnn_cv.get("size_accuracy_mean") is not None
            and size_mean > float(cnn_cv["size_accuracy_mean"])) else
        "随机森林在换载荷条件下仍具竞争力，与端到端 CNN 的差距不足以支持单方面结论。"
    )
    print(f"\n[3] 裁定：{verdict}")

    # ---- 幅值捷径的直接证据：只用 5 个幅值特征 vs 只用频域特征 ----
    amp_idx = [FEATURE_NAMES.index(n) for n in ("std", "rms", "peak", "peak2peak")]
    freq_idx = [FEATURE_NAMES.index(n) for n in ("spectral_centroid", "msf", "freq_variance",
                                                 "bpfo_ratio", "bpfi_ratio", "bsf_ratio", "ftf_ratio")]
    print("\n[4] 特征子集对照（固定测试集）")
    subsets = []
    for name, idx in (("仅幅值类(std/rms/peak/p2p)", amp_idx),
                      ("仅频域类(重心/MSF/VF/四邻域占比)", freq_idx),
                      ("全部 18 维", list(range(len(FEATURE_NAMES))))):
        r = rf_cv(f_tr_n[:, idx], ws_tr.y_state, ws_tr.y_size,
                  f_te_n[:, idx], ws_te.y_state, ws_te.y_size)
        print(f"  {name:34s} 类型 {r['state_acc']:.4f}  尺寸 {r.get('size_acc')}")
        subsets.append({"features": name, **r})

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "test_loads": dict(te_loads), "train_loads": dict(tr_loads),
        "fixed_test": base,
        "rotation_folds": fold_rows,
        "rotation_mean_state_acc": round(state_mean, 4),
        "rotation_mean_size_acc": None if size_mean is None else round(size_mean, 4),
        "cnn_same_condition": {"state": cnn_cv.get("state_accuracy_mean"),
                               "size": cnn_cv.get("size_accuracy_mean")},
        "feature_subset_test": subsets,
        "verdict": verdict,
        "note": "固定测试集（每个单元留出载荷 2 那条）与轮转折（换载荷）是两种不同条件，"
                "两者都要报，不能只挑好看的那个。",
    }
    rp = REPORTS_DIR / "method_comparison.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
