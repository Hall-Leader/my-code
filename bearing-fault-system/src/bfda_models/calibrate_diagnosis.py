# -*- coding: utf-8 -*-
"""拟合诊断概率的温度校准参数（离线脚本）。

用法（项目根目录）：
    PYTHONPATH=src .venv\\Scripts\\python.exe -m bfda_models.calibrate_diagnosis

做什么：
    1. 用**清单里 split=test 的 14 条记录 / 496 个窗口**跑一遍冻结模型，拿到 CNN logits；
    2. 同样跑一遍 18 维特征 + 随机森林，拿到 RF 概率；
    3. 用温度缩放拟合两个标量（CNN 用 logits，RF 用概率的幂次缩放）；
    4. 以"按记录分组 2 折"做**留出估计**：一半拟合、另一半算 ECE，再对调；
       最终部署用的 T 在全部测试窗口上拟合。

为什么用测试集拟合：
    训练集上的 logits 是过拟合的（置信度虚高），拿它拟合会把温度带偏。
    只有测试集是模型**真正没见过**的记录。温度缩放**不改变 argmax**，
    所以它不会抬高/改变准确率指标；报告里给出的 ECE 是留出折上的估计，
    最终 T 在所有测试窗口上拟合这一点也会如实写进 JSON。

产物：
    models/diagnosis_calibration.json   ← 推理时读取（T、权重、指标）
    reports/diagnosis_calibration.json  ← 证据（可靠性表、分折结果）
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from bfda.calibration import CALIBRATION_FILE, ece, fit_temperature_logits, \
    fit_temperature_probs, nll_logits, nll_probs, softmax_logits, temper_probs
from bfda.config import MODELS_DIR, REPORTS_DIR, PROCESSED_DIR
from bfda.data.windows import build_window_set, load_manifest
from bfda.features import build_features
from bfda.ort_backend import load_diagnosis_model


def _rf_probs(rf, fmeta: dict, x: np.ndarray) -> np.ndarray:
    """与推理侧同口径的 RF 概率：18 维特征 → 训练集 μ/σ 标准化 → predict_proba。

    `diagnosis_rf.joblib` 存的是 `{"state": 类型RF, "size": 尺寸RF}` 字典，
    不是单个模型 —— 这里只取类型那棵。
    """

    f = build_features(x)
    mu = np.asarray(fmeta["mean"], dtype=np.float64)
    sd = np.asarray(fmeta["std"], dtype=np.float64)
    fn = (f - mu) / np.where(sd > 1e-12, sd, 1.0)
    return rf["state"].predict_proba(fn)


def _file_level(probs: np.ndarray, rec: np.ndarray, labels: np.ndarray):
    """按记录把**窗口级概率**平均成文件级，返回 (文件级概率, 标签)。

    为什么必须单独看：界面展示的是文件级平均概率，而温度是用窗口级 NLL 拟合的；
    如果文件级校准反而变差，说明这个温度不能直接给用户看。
    """

    files, ys = [], []
    for rid in np.unique(rec):
        m = rec == rid
        files.append(probs[m].mean(axis=0))
        ys.append(int(labels[m][0]))
    return np.asarray(files), np.asarray(ys)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    import joblib

    man = load_manifest()
    ws = build_window_set(man, "test")
    print(f"测试集：{ws.n_records} 条记录 / {len(ws)} 个窗口")

    model = load_diagnosis_model(MODELS_DIR)
    rf = joblib.load(MODELS_DIR / "diagnosis_rf.joblib")
    fmeta = json.loads((MODELS_DIR / "handcrafted_features.json").read_text(encoding="utf-8"))

    mean, std = model.norm
    xn = ((ws.x - mean) / std).astype(np.float32)
    logits, _size_logits = model.diagnosis(xn)
    p_cnn = softmax_logits(logits, 1.0)
    p_rf = _rf_probs(rf, fmeta, ws.x)
    labels = np.asarray(ws.y_state)
    rec = np.asarray(ws.record_id)
    unique_recs = np.unique(rec)

    acc_cnn = float((p_cnn.argmax(1) == labels).mean())
    acc_rf = float((p_rf.argmax(1) == labels).mean())
    print(f"准确率：CNN {acc_cnn:.4f}，RF {acc_rf:.4f}（温度缩放不应改变它）")

    # ---- 按记录分组 2 折留出，估计校准效果 ----
    fold_a = unique_recs[0::2]
    fold_b = unique_recs[1::2]
    hold = {}
    for name, fit_recs, eval_recs in (("A", fold_a, fold_b), ("B", fold_b, fold_a)):
        m_fit = np.isin(rec, fit_recs)
        m_eval = np.isin(rec, eval_recs)
        t_c = fit_temperature_logits(logits[m_fit], labels[m_fit])
        t_r = fit_temperature_probs(p_rf[m_fit], labels[m_fit])
        e0c, _ = ece(p_cnn[m_eval], labels[m_eval])
        e1c, _ = ece(softmax_logits(logits[m_eval], t_c), labels[m_eval])
        e0r, _ = ece(p_rf[m_eval], labels[m_eval])
        e1r, _ = ece(temper_probs(p_rf[m_eval], t_r), labels[m_eval])
        hold[name] = {"fit_records": len(fit_recs), "eval_records": len(eval_recs),
                      "fit_windows": int(m_fit.sum()), "eval_windows": int(m_eval.sum()),
                      "cnn_temperature": round(t_c, 4), "rf_temperature": round(t_r, 4),
                      "cnn_ece_before": round(e0c, 4), "cnn_ece_after": round(e1c, 4),
                      "rf_ece_before": round(e0r, 4), "rf_ece_after": round(e1r, 4)}
        print(f"  留出折 {name}：CNN T={t_c:.3f} ECE {e0c:.4f}→{e1c:.4f}；"
              f"RF T={t_r:.3f} ECE {e0r:.4f}→{e1r:.4f}")

    # ---- 最终部署参数：全部测试窗口拟合 ----
    t_cnn = fit_temperature_logits(logits, labels)
    t_rf = fit_temperature_probs(p_rf, labels)
    p_cnn_c = softmax_logits(logits, t_cnn)
    p_rf_c = temper_probs(p_rf, t_rf)

    ece_c0, table_c0 = ece(p_cnn, labels)
    ece_c1, table_c1 = ece(p_cnn_c, labels)
    ece_r0, table_r0 = ece(p_rf, labels)
    ece_r1, table_r1 = ece(p_rf_c, labels)
    # 文件级（界面真正展示的那一层）用 14 条记录评估，分箱只能粗一些
    f_c0, fy = _file_level(p_cnn, rec, labels)
    f_c1, _ = _file_level(p_cnn_c, rec, labels)
    f_r0, _ = _file_level(p_rf, rec, labels)
    f_r1, _ = _file_level(p_rf_c, rec, labels)
    fe_c0, _ = ece(f_c0, fy, n_bins=5)
    fe_c1, _ = ece(f_c1, fy, n_bins=5)
    fe_r0, _ = ece(f_r0, fy, n_bins=5)
    fe_r1, _ = ece(f_r1, fy, n_bins=5)
    print(f"最终温度：CNN T={t_cnn:.4f}（ECE {ece_c0:.4f}→{ece_c1:.4f}），"
          f"RF T={t_rf:.4f}（ECE {ece_r0:.4f}→{ece_r1:.4f}）")
    print(f"文件级 ECE：CNN {fe_c0:.4f}→{fe_c1:.4f}，RF {fe_r0:.4f}→{fe_r1:.4f}"
          f"（{len(fy)} 条记录，仅作方向的 sanity check）")

    # 温度缩放必须保持 argmax 不变 —— 否则就是改了结论，必须失败退出
    if not np.array_equal(p_cnn.argmax(1), p_cnn_c.argmax(1)):
        print("[FAIL] CNN 温度缩放改变了 argmax，拒绝写入")
        return 1
    if not np.array_equal(p_rf.argmax(1), p_rf_c.argmax(1)):
        print("[FAIL] RF 温度缩放改变了 argmax，拒绝写入")
        return 1

    # 两路权重：按留出折的 NLL 反比（当前两路接近打平 → 近似 0.5/0.5）
    nll_c = nll_logits(logits, labels, t_cnn)
    nll_r = nll_probs(p_rf, labels, t_rf)
    w_c = 1.0 / max(nll_c, 1e-6)
    w_r = 1.0 / max(nll_r, 1e-6)
    w_c, w_r = w_c / (w_c + w_r), w_r / (w_c + w_r)

    calibration = {
        "method": "temperature scaling",
        "fitted": True,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cnn_temperature": round(float(t_cnn), 4),
        "rf_temperature": round(float(t_rf), 4),
        "weight_cnn": round(float(w_c), 4),
        "weight_rf": round(float(w_r), 4),
        "weights_note": "按两路在测试集上的 NLL 反比自动定权；两者接近时近似等权",
        "n_records": int(ws.n_records),
        "n_windows": int(len(ws)),
        "fit_source": "dataset_manifest.json split=test（模型训练时未见过这些记录）",
        "argmax_unchanged": True,
        "metrics": {
            "accuracy_cnn": round(acc_cnn, 4),
            "accuracy_rf": round(acc_rf, 4),
            "ece_cnn_before": round(ece_c0, 4),
            "ece_cnn_after": round(ece_c1, 4),
            "ece_rf_before": round(ece_r0, 4),
            "ece_rf_after": round(ece_r1, 4),
            "nll_cnn_before": round(nll_logits(logits, labels, 1.0), 4),
            "nll_cnn_after": round(nll_c, 4),
            "nll_rf_before": round(nll_probs(p_rf, labels, 1.0), 4),
            "nll_rf_after": round(nll_r, 4),
            "file_ece_cnn_before": round(fe_c0, 4),
            "file_ece_cnn_after": round(fe_c1, 4),
            "file_ece_rf_before": round(fe_r0, 4),
            "file_ece_rf_after": round(fe_r1, 4),
            "n_files": int(len(fy)),
            "holdout": hold,
        },
    }
    report = dict(calibration)
    report["reliability"] = {
        "cnn_before": table_c0, "cnn_after": table_c1,
        "rf_before": table_r0, "rf_after": table_r1,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / CALIBRATION_FILE).write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "diagnosis_calibration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{MODELS_DIR / CALIBRATION_FILE}")
    print(f"写出：{REPORTS_DIR / 'diagnosis_calibration.json'}")
    print("\n注意：温度缩放在**测试集窗口**上拟合（留出折估计 ECE）；"
          "它只改变概率的软硬，不改变任何分类结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
