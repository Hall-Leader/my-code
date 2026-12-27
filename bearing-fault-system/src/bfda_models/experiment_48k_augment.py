"""48 kHz 样本增广的 A/B 实验（目标：修补 §6.2 的"滚动体小尺寸欠分档"）。

实验设计（必须同条件对比，否则数字没有意义）：
    **4 折逐单元留一**（leave-one-record-out per cell）
      * 12k 侧每个 (类型,尺寸) 单元有 4 条记录（载荷 0/1/2/3 各一）
      * 第 f 折：每单元留出载荷 == f 的那条 12k 记录作验证；其余 3 条 + 全部 Normal 进训练
      * **该单元的 48k 对应记录也一并留出** —— 48k 与 12k 是同一次试验的两种采样，
        不排除就等于把测试记录喂进了训练（最隐蔽的一种泄漏）
      * 每折跑两次：`A = 仅 12k`，`B = 12k + 48k（抽取后）`，其余配置完全一致

评估重点（按重要性）：
    1. **尺寸准确率**（全局）—— 这次要修的总体指标
    2. **0.007 英寸类的召回** —— §6.2 指出的弱点就在这里
    3. **Ball × 0.007 单元格准确率** —— 最细粒度，直接对应那条记录
    4. 类型准确率（确认增广没有把类型判定搞坏）

产出：reports/aug48k_ab_experiment.json
用法：PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.experiment_48k_augment
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np

from bfda.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from bfda.data.cwru48k import Record48, iter_48k_records, read_48k_signal
from bfda.data.inventory import RecordMeta, iter_12k_de_records
from bfda.data.windows import WINDOW, build_window_set, load_manifest, subset_by_records
from bfda.labels import SIZE_NAMES, STATE_NAMES
from .multitask import N_SIZE
from .train_multitask import TrainConfig, evaluate, predict, train_one

E = WINDOW


def cut_windows_flat(x: np.ndarray) -> np.ndarray:
    """把长序列切成 (n, 1, E) 的窗口（非重叠）。"""

    n = x.size // E
    if n <= 0:
        return np.empty((0, 1, E), dtype=np.float32)
    return x[: n * E].reshape(n, 1, E).astype(np.float32)


def pair_48k_with_cells(rec12: list[RecordMeta], rec48: list[Record48]) -> dict:
    """把 48k 记录按 (类型,尺寸) 单元归好，供按折取用。"""

    cells: dict[tuple, list[Record48]] = defaultdict(list)
    for r in rec48:
        if r.usable:
            cells[(r.kind, r.size_inch)].append(r)
    return cells


def build_augmented_train(rec12_train: list[RecordMeta], rec48_train: list[Record48],
                          mean: float, std: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造训练集：返回 (x, y_state, y_size)，已按给定统计量归一化。

    `rec48_train` 为空时就是纯 12k 方案 —— A/B 两个方案共用这一条代码路径，
    避免"两个方案其实跑的不是同一套预处理"这类隐蔽差异。
    """

    from scipy.io import loadmat

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    yz: list[np.ndarray] = []

    for r in rec12_train:
        mat = loadmat(r.path)
        key = next(k for k in mat if k.endswith("_DE_time"))
        sig = np.asarray(mat[key]).ravel().astype(np.float32)[: r.n_de]
        w = cut_windows_flat(sig)
        if w.shape[0] == 0:
            continue
        xs.append(w)
        ys.append(np.full(w.shape[0], STATE_NAMES.index(r.state), dtype=np.int64))
        yz.append(np.full(w.shape[0],
                          SIZE_NAMES.index(f"{r.size_inch:.3f} in") if r.size_inch else -1,
                          dtype=np.int64))

    for r in rec48_train:
        w = cut_windows_flat(read_48k_signal(r))
        if w.shape[0] == 0:
            continue
        xs.append(w)
        ys.append(np.full(w.shape[0], STATE_NAMES.index(r.state), dtype=np.int64))
        yz.append(np.full(w.shape[0],
                          SIZE_NAMES.index(f"{r.size_inch:.3f} in") if r.size_inch else -1,
                          dtype=np.int64))

    x = np.concatenate(xs)
    x = ((x - mean) / std).astype(np.float32)
    return x, np.concatenate(ys), np.concatenate(yz)


def stats_of(rec12: list[RecordMeta]) -> tuple[float, float]:
    """用给定训练记录算归一化统计量（**只吃训练集**，不碰验证集 —— 这是泄漏红线）。

    逐记录流式计算，不把所有波形堆进内存：52 条 × ~12 万点 ≈ 6400 万点，
    堆起来要 250 MB，而这里只需要 sum / sum of squares。
    """

    from scipy.io import loadmat

    total = total_sq = 0.0
    n = 0
    for r in rec12:
        mat = loadmat(r.path)
        key = next(k for k in mat if k.endswith("_DE_time"))
        sig = np.asarray(mat[key]).ravel().astype(np.float64)[: r.n_de]
        total += float(sig.sum())
        total_sq += float((sig ** 2).sum())
        n += sig.size
    mean = total / max(n, 1)
    var = max(total_sq / max(n, 1) - mean ** 2, 1e-12)
    return mean, float(np.sqrt(var))


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = TrainConfig(epochs=60)
    man = load_manifest()

    rec12_all = [r for r in iter_12k_de_records() if r.batch == "A"]
    rec48 = [r for r in iter_48k_records() if r.usable]
    cells48 = pair_48k_with_cells(rec12_all, rec48)

    cells12: dict[tuple, list[RecordMeta]] = defaultdict(list)
    for r in rec12_all:
        if r.kind != "Normal":
            cells12[(r.kind, r.size_inch)].append(r)
    for k in cells12:
        cells12[k].sort(key=lambda r: r.load)
    normal12 = [r for r in rec12_all if r.kind == "Normal"]
    normal_holdout = next(r for r in normal12 if r.load == 2)     # 与 D15 测试集口径一致

    print(f"12k 主集 {len(rec12_all)} 条；48k 可用 {len(rec48)} 条 / "
          f"{sum(r.windows for r in rec48)} 窗")
    print(f"12k 故障单元 {len(cells12)} 个；48k 覆盖单元 {len(cells48)} 个")
    print(f"每折验证集 = 22 个单元各留 1 条 12k 记录 + normal_2\n")

    ws_test = build_window_set(man, "test")
    folds: list[dict] = []

    for load in (0, 1, 2, 3):
        tr12 = [r for r in normal12 if r.rel != normal_holdout.rel]
        va12: list[RecordMeta] = []
        held48: list[Record48] = []

        for cell in sorted(cells12, key=str):
            recs = cells12[cell]
            by_load = {r.load: r for r in recs}
            if load not in by_load:
                tr12.extend(recs)
                continue
            va12.append(by_load[load])
            for r in recs:
                if r.rel != by_load[load].rel:
                    tr12.append(r)
            # ★ 留出的 48k = **同载荷**那条。CWRU 里"载荷 n"代表同一次试验的第 n 组录制，
            #   12k 与 48k 是同一台的两种采样率，所以 (单元, 载荷) 相同的那条 48k
            #   正是被验证记录的"另一种采样"，必须留出。
            #   ⚠️ 不能把该单元 48k 全部留出：13 个单元全都含载荷 0~3，
            #   那样会在每一折都把 48k 清空（首版就是这么静默失效的：两个方案
            #   训练窗数相同 1427 = 1427，却没有任何报错）。
            by_load48 = {r.load: r for r in cells48.get(cell, [])}
            if load in by_load48:
                held48.append(by_load48[load])

        tr48 = [r for r in rec48 if r not in held48]
        if not tr48:
            raise AssertionError("48k 训练记录为空 —— 留出逻辑写错了，拒绝继续")

        va_rel = {r.rel for r in va12} | {normal_holdout.rel}
        va_ws = subset_by_records(ws_test, np.array([r["rel"] in va_rel for r in ws_test.records]))

        mean, std = stats_of(tr12)
        x_va = va_ws.normalized(mean, std)
        fault = va_ws.y_size >= 0
        sel007 = fault & (va_ws.y_size == 0)
        ball007 = sel007 & (va_ws.y_state == STATE_NAMES.index("Ball"))

        results: dict = {"fold": load, "val_load": load,
                         "n_val_records": va_ws.n_records, "n_val_windows": len(va_ws)}
        for tag, use48 in (("A_12k_only", False), ("B_12k_plus_48k", True)):
            x_tr, y_st, y_sz = build_augmented_train(tr12, tr48 if use48 else [], mean, std)
            model, _ = train_one(cfg, x_tr, y_st, y_sz, x_va, va_ws.y_state, va_ws.y_size,
                                 verbose=False)
            ps, pz = predict(model, x_va)
            ev = evaluate(va_ws, ps, pz)
            pred_size = pz.argmax(1)
            results[tag] = {
                "n_train_windows": int(x_tr.shape[0]),
                "state_acc": ev["state"]["accuracy"],
                "size_acc": ev.get("size", {}).get("accuracy"),
                "size_acc_0p007": round(float((pred_size[sel007] == 0).mean()), 4) if sel007.any() else None,
                "size_acc_ball_0p007": round(float((pred_size[ball007] == 0).mean()), 4) if ball007.any() else None,
                "size_n_0p007": int(sel007.sum()),
            }
            r = results[tag]
            print(f"  折{load} {tag:16s} 训练 {r['n_train_windows']:5d} 窗  "
                  f"类型 {r['state_acc']:.4f}  尺寸 {r['size_acc']:.4f}  "
                  f"0.007类 {r['size_acc_0p007']}  Ball0.007 {r['size_acc_ball_0p007']}")
        if results["A_12k_only"]["n_train_windows"] == results["B_12k_plus_48k"]["n_train_windows"]:
            raise AssertionError(
                f"折 {load}：两个方案训练窗数相同（{results['A_12k_only']['n_train_windows']}），"
                "48k 增广未生效 —— 静默失效比报错更糟，直接中断")
        folds.append(results)

    summary: dict = {}
    for tag in ("A_12k_only", "B_12k_plus_48k"):
        def agg(key: str) -> float | None:
            vals = [f[tag][key] for f in folds if f[tag].get(key) is not None]
            return round(float(np.mean(vals)), 4) if vals else None
        summary[tag] = {
            "state_acc": agg("state_acc"), "size_acc": agg("size_acc"),
            "size_acc_0p007": agg("size_acc_0p007"),
            "size_acc_ball_0p007": agg("size_acc_ball_0p007"),
            "n_train_windows_mean": round(float(np.mean([f[tag]["n_train_windows"] for f in folds])), 1),
        }

    print("\n=== 汇总（4 折均值）===")
    print(f"{'方案':18s} {'训练窗':>7s} {'类型acc':>8s} {'尺寸acc':>8s} "
          f"{'0.007类':>8s} {'Ball×0.007':>11s}")
    for tag in ("A_12k_only", "B_12k_plus_48k"):
        s = summary[tag]
        print(f"{tag:18s} {s['n_train_windows_mean']:7.0f} {s['state_acc']:8.4f} "
              f"{s['size_acc']:8.4f} {str(s['size_acc_0p007']):>8s} "
              f"{str(s['size_acc_ball_0p007']):>11s}")

    d_size = (summary["B_12k_plus_48k"]["size_acc"] or 0) - (summary["A_12k_only"]["size_acc"] or 0)
    d_ball = ((summary["B_12k_plus_48k"]["size_acc_ball_0p007"] or 0)
              - (summary["A_12k_only"]["size_acc_ball_0p007"] or 0))
    verdict = (
        f"48k 增广：尺寸准确率 {d_size:+.4f}，Ball×0.007 单元 {d_ball:+.4f}（"
        + ("有效提升" if d_ball > 0.02 else "未见实质改善" if d_ball > -0.02 else "反而变差")
        + "）。限制条件：Normal 类无 48k 数据；48k 抽取序列与原生 12k 不是同一份数据，"
          "故仅用于扩充训练池，评估仍以 12k 原生测试集为准。")
    print("\n" + verdict)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"design": "4 折逐单元留一，同时留出该单元的 48k 对应记录",
           "config": asdict(cfg), "n_48k_records": len(rec48),
           "n_48k_windows": sum(r.windows for r in rec48),
           "folds": folds, "summary": summary, "verdict": verdict}
    rp = REPORTS_DIR / "aug48k_ab_experiment.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
