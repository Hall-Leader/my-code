"""SVM / 随机森林基线（报告 §4.2、§2.4 明确要求的对比基线）。

报告 §4.2 把 SVM(RBF) 与随机森林列为"对比基线"，§4.3 说"保留作为对比基线（输入为
第 2 章特征向量），用于验证特征工程路线的有效性"。所以这个脚本的意义不只是"再跑两个模型"：

    **它回答"端到端 1D-CNN 到底比手工特征强多少"这个问题。**
    如果基线跟 CNN 打平，那 §4.3 选 1D-CNN 的理由就不成立 —— 这个结论必须让数据说话。

特征按报告 §2.4 的推荐组合实现（时域冲击类 + 频域特征频率能量占比），
并且**全部因果**：每个窗口只用自己的 4096 点，不跨窗口取统计量。
归一化用训练集统计量，测试集复用（与 CNN 同一条纪律）。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.train_baselines
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from bfda.config import BEARING, MODELS_DIR, REPORTS_DIR
from bfda.data.windows import SIZE_CLASSES, build_window_set, load_manifest
from bfda.signal.fault_freq import characteristic_frequencies

FS = 12_000
# 报告 §1.2 的四档载荷对应转速的中位数（用于把频域特征频率映射到本数据集）
RPM_BY_LOAD = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}

FEATURE_NAMES = [
    "mean", "std", "rms", "peak", "peak2peak", "kurtosis", "skewness",
    "crest", "impulse", "clearance", "shape",
    "spectral_centroid", "msf", "freq_variance",
    "bpfo_ratio", "bpfi_ratio", "bsf_ratio", "ftf_ratio",
]


def time_features(x: np.ndarray) -> np.ndarray:
    """时域特征（报告 §2.1 表 3 的全部 11 项）。x: (n, L)。"""

    mean = x.mean(axis=1)
    std = x.std(axis=1)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = np.abs(x).max(axis=1)
    p2p = x.max(axis=1) - x.min(axis=1)
    mu = mean[:, None]
    s = np.where(std[:, None] > 1e-12, std[:, None], 1.0)
    kurt = np.mean(((x - mu) / s) ** 4, axis=1)
    skew = np.mean(((x - mu) / s) ** 3, axis=1)
    absmean = np.abs(x).mean(axis=1)
    sqrtmean = np.sqrt(np.abs(x)).mean(axis=1) ** 2
    safe = lambda v: np.where(np.abs(v) > 1e-12, v, 1e-12)  # noqa: E731
    return np.column_stack([
        mean, std, rms, peak, p2p, kurt, skew,
        peak / safe(rms), peak / safe(absmean), peak / safe(sqrtmean), rms / safe(absmean),
    ])


def freq_features(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """频域特征：重心/MSF/频率方差 + 四个故障特征频率邻域的能量占比。

    特征频率按**该窗口对应的载荷档**取转速算 —— 但窗口本身不知道载荷，
    所以这里用四档转速分别算一遍、取最大占比？不 —— 那等于偷看标签。
    做法改为：用**四档转速的平均值**算一组理论频率，对四个邻域一起取能量占比。
    这样特征与标签无关，是纯因果的（代价是频率分辨率对冲了载荷差异，
    这也是基线本来就该承受的劣势，如实记录）。
    """

    n, L = x.shape
    X = np.abs(np.fft.rfft(x * np.hanning(L)[None, :], axis=1))
    f = np.fft.rfftfreq(L, 1.0 / fs)
    tot = X.sum(axis=1) + 1e-12

    fc = (X * f[None, :]).sum(axis=1) / tot
    msf = (X * (f[None, :] ** 2)).sum(axis=1) / tot
    vf = msf - fc ** 2

    rpm_mean = float(np.mean(list(RPM_BY_LOAD.values())))
    cf = characteristic_frequencies(rpm_mean, BEARING)
    ratios = []
    for key in ("BPFO", "BPFI", "BSF", "FTF"):
        center = cf[key]
        band = (f >= center * 0.9) & (f <= center * 1.1)
        if band.sum() == 0:
            ratios.append(np.zeros(n))
        else:
            ratios.append(X[:, band].sum(axis=1) / tot)
    return np.column_stack([fc, msf, vf] + ratios)


def build_features(x: np.ndarray) -> np.ndarray:
    """x: (n, 1, L) -> (n, 18) 特征矩阵。"""

    flat = x[:, 0, :]
    return np.column_stack([time_features(flat), freq_features(flat)])


@dataclass
class BaselineResult:
    name: str
    state_accuracy: float
    state_macro_f1: float
    size_accuracy: float | None
    size_macro_f1: float | None
    fit_seconds: float
    extra: dict = field(default_factory=dict)


def _fit_eval(name, model, f_tr, y_tr, f_te, y_te, size_tr=None, size_te=None) -> BaselineResult:
    t0 = time.time()
    model.fit(f_tr, y_tr)
    fit_s = time.time() - t0
    pred = model.predict(f_te)
    res = BaselineResult(
        name=name,
        state_accuracy=round(float(accuracy_score(y_te, pred)), 4),
        state_macro_f1=round(float(f1_score(y_te, pred, average="macro", zero_division=0)), 4),
        size_accuracy=None, size_macro_f1=None, fit_seconds=round(fit_s, 2),
    )
    if size_tr is not None and (size_tr >= 0).any():
        m_tr, m_te = size_tr >= 0, size_te >= 0
        model2 = model.__class__(**model.get_params())
        model2.fit(f_tr[m_tr], size_tr[m_tr])
        pred2 = model2.predict(f_te[m_te])
        res.size_accuracy = round(float(accuracy_score(size_te[m_te], pred2)), 4)
        res.size_macro_f1 = round(float(f1_score(size_te[m_te], pred2, average="macro", zero_division=0)), 4)
    return res


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    man = load_manifest()
    ws_tr = build_window_set(man, "train")
    ws_te = build_window_set(man, "test")
    print(f"train {ws_tr.n_records} 记录/{len(ws_tr)} 窗，test {ws_te.n_records} 记录/{len(ws_te)} 窗")

    f_tr, f_te = build_features(ws_tr.x), build_features(ws_te.x)
    mu, sd = f_tr.mean(axis=0), f_tr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    f_tr_n, f_te_n = (f_tr - mu) / sd, (f_te - mu) / sd   # 归一化只用训练集统计量
    print(f"特征矩阵：{f_tr_n.shape}，{len(FEATURE_NAMES)} 维")

    results = [
        _fit_eval("SVM(RBF, C=10, gamma=scale)", SVC(C=10.0, gamma="scale"),
                  f_tr_n, ws_tr.y_state, f_te_n, ws_te.y_state, ws_tr.y_size, ws_te.y_size),
        _fit_eval("RandomForest(400 树)", RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1),
                  f_tr_n, ws_tr.y_state, f_te_n, ws_te.y_state, ws_tr.y_size, ws_te.y_size),
    ]

    print(f"\n{'模型':34s} {'类型acc':>8s} {'类型宏F1':>9s} {'尺寸acc':>8s} {'尺寸宏F1':>9s} {'拟合s':>7s}")
    for r in results:
        print(f"{r.name:34s} {r.state_accuracy:8.4f} {r.state_macro_f1:9.4f} "
              f"{str(r.size_accuracy):>8s} {str(r.size_macro_f1):>9s} {r.fit_seconds:7.2f}")

    # 与 CNN 对照
    cnn = None
    cnn_path = REPORTS_DIR / "diagnosis_multitask.json"
    if cnn_path.exists():
        cnn = json.loads(cnn_path.read_text(encoding="utf-8"))["test"]
        print(f"\n对照（同一测试集）:")
        print(f"{'1D-CNN 双头（端到端）':34s} {cnn['state']['accuracy']:8.4f} "
              f"{cnn['state']['macro_f1']:9.4f} {cnn['size']['accuracy']:8.4f} "
              f"{cnn['size']['macro_f1']:9.4f}       -")

    # 随机森林的特征重要性（可解释性，报告 §4.2 提到"可解释性好"）
    rf = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=1).fit(f_tr_n, ws_tr.y_state)
    imp = sorted(zip(FEATURE_NAMES, rf.feature_importances_), key=lambda kv: -kv[1])
    print("\n随机森林特征重要性前 8：")
    for name, v in imp[:8]:
        print(f"    {name:20s} {v:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "features": FEATURE_NAMES,
        "fs": FS,
        "note": "特征全部因果（仅用窗口内 4096 点）；归一化统计量只取自训练集；"
                "频域特征频率用四档转速均值算（不偷看载荷标签）",
        "baselines": [
            {"name": r.name, "state_accuracy": r.state_accuracy, "state_macro_f1": r.state_macro_f1,
             "size_accuracy": r.size_accuracy, "size_macro_f1": r.size_macro_f1,
             "fit_seconds": r.fit_seconds} for r in results
        ],
        "feature_importance_state": {n: round(float(v), 6) for n, v in imp},
        "cnn_reference": None if cnn is None else {
            "state_accuracy": cnn["state"]["accuracy"], "state_macro_f1": cnn["state"]["macro_f1"],
            "size_accuracy": cnn["size"]["accuracy"], "size_macro_f1": cnn["size"]["macro_f1"],
        },
    }
    rp = REPORTS_DIR / "diagnosis_baselines.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
