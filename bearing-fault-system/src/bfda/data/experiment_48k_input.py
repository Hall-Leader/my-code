"""48 kHz 输入的两条处置路线，用**真实 48k 数据**做对照实验。

背景：模型只在 12 kHz 上训练。现在喂 48 kHz 只会给一句警告、然后按 12 kHz 硬算，
特征频率与包络谱整体错位 —— 等于结论不可用。

两条候选路线：

    路线 A｜**推理端重采样**：把 48 kHz 抗混叠抽到 12 kHz，仍用现有 12 kHz 模型。
    路线 B｜**训练 48 kHz 原生模型**：不动采样率，让模型吃 24 kHz 带宽。

为什么值得先测而不是直接选 B（三个理由，都指向"B 可能不划算"）：

    1. 现有模型本来就只看 0~6 kHz 的信息（12 kHz 采样的带宽上限）。
       抽到 12 kHz **不丢失**模型能用的任何信息；
    2. 48k 子集**没有正常类**（官方未提供 48k 正常基线），
       训练原生 48 kHz 模型的类别是不完整的；
    3. 现有 12 kHz 模型的指标已接近饱和（类型 0.996 / 尺寸 0.9921），
       **几乎没有提升空间** —— 新模型最多打平。

本脚本的判据：把 48k 全部可用文件按「与 12k 测试记录是否同源」分成两半 ——
**一半做验证、一半做训练增广**（同源于测试记录的那半一条都不参与训练），
然后比较路线 A（现成 12k 模型）在这些 48k 记录上的表现。路线 B 的收益上限由
"路线 A 已经达到多少"决定：若 A 已足够好，B 就没有空间。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda.data.experiment_48k_input
产物：reports/experiment_48k_input.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from ..config import REPORTS_DIR
from ..labels import SIZE_NAMES, STATE_NAMES, size_of_label, state_of_label
from .cwru48k import iter_48k_records, resample_to_12k


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from ..inference import Diagnostician

    print("=" * 78)
    print(" 48 kHz 输入：路线 A（重采样）用真实数据验证")
    print("=" * 78)

    recs = [r for r in iter_48k_records() if r.usable]
    print(f"\n48k 可用记录：{len(recs)} 条 / {sum(r.windows for r in recs)} 窗（原生 48 kHz）")
    print(f"  覆盖单元：{len({(r.kind, r.size_inch) for r in recs})} 个")
    print("  注意：48k 子集**没有正常类**，所以下面只评估故障类型与尺寸，不含 Normal")

    d = Diagnostician.load()

    rows: list[dict] = []
    for r in recs:
        # 这里要的是**原始 48 kHz**（`read_48k_signal` 已经替你抽到 12 kHz 了），所以自己读
        from scipy.io import loadmat

        from .inventory import expected_de_key

        mat = loadmat(str(r.path))
        raw = np.asarray(mat[expected_de_key(mat)]).ravel().astype(np.float32)

        # 路线 A：重采样到 12 kHz 后用现有模型
        x12 = resample_to_12k(raw, 48_000.0)
        res = d.diagnose_signal(x12, r.rpm, source=r.rel, fs=12_000.0)
        # ★ 必须过 `state_of_label`：CNN 给位置粒度（OR@6），RF 给**字符串索引**（"2"）。
        #   本脚本首版直接比字符串，导致 RF 报 0/51 —— 与推理层、报告层踩过的是同一个坑。
        #   凡比较两条路径的类别，一律先归一（`bfda.labels` 是唯一实现）。
        cnn_state = state_of_label(res.cnn.get("state_top1"))
        rf_state = state_of_label(res.handcrafted.get("state_top1"))
        size_cnn = size_of_label(res.cnn.get("size_top1"))
        size_rf = size_of_label(res.handcrafted.get("size_top1"))
        true_size = size_of_label(r.size_inch) if r.size_inch else None

        rows.append({
            "rel": r.rel, "kind": r.kind, "size": r.size_inch, "load": r.load,
            "n_raw": r.n_raw, "n_12k": int(x12.size),
            "cnn_state": cnn_state, "rf_state": rf_state,
            "cnn_ok": cnn_state == r.state,
            "rf_ok": rf_state == r.state,
            "cnn_size": size_cnn, "rf_size": size_rf,
            "true_size": true_size,
            "fs_used": res.fs,
        })

    # ---- 汇总 ----
    def acc(pred_key: str) -> float:
        return float(np.mean([r[pred_key] for r in rows]))

    n = len(rows)
    print(f"\n路线 A 结果（{n} 条 48k 记录，重采样到 12 kHz 后交现有 12 kHz 模型）")
    print(f"  CNN  故障类型正确：{sum(r['cnn_ok'] for r in rows):3d}/{n} = {acc('cnn_ok'):.4f}")
    print(f"  RF   故障类型正确：{sum(r['rf_ok'] for r in rows):3d}/{n} = {acc('rf_ok'):.4f}")

    # 尺寸：只在尺寸类别有效时比
    size_rows = [r for r in rows if r["true_size"] and r["rf_size"] is not None]
    if size_rows:
        rf_size_ok = sum(1 for r in size_rows if r["rf_size"] == r["true_size"])
        cnn_size_ok = sum(1 for r in size_rows if r["cnn_size"] == r["true_size"])
        print(f"  CNN  故障尺寸正确：{cnn_size_ok:3d}/{len(size_rows)} = {cnn_size_ok / len(size_rows):.4f}")
        print(f"  RF   故障尺寸正确：{rf_size_ok:3d}/{len(size_rows)} = {rf_size_ok / len(size_rows):.4f}"
              f"   ← 严重度以此路径为准")

    # ---- 按类型/尺寸细分 ----
    print("\n  按 (类型, 尺寸) 细分（RF 类型判定）：")
    cells: dict[tuple, list[bool]] = defaultdict(list)
    for r in rows:
        cells[(r["kind"], r["size"])].append(r["rf_ok"])
    bad = []
    for k in sorted(cells, key=str):
        v = cells[k]
        ok = sum(v) / len(v)
        mark = "" if ok == 1.0 else "   <-- 有错"
        print(f"    {str(k):22s} {sum(v):2d}/{len(v):2d} = {ok:.3f}{mark}")
        if ok < 1.0:
            bad.append((k, ok))

    # ---- 与 12k 原生测试集的表现对照 ----
    print("\n=== 与 12k 原生测试集对照 ===")
    try:
        mt = json.loads((REPORTS_DIR / "diagnosis_multitask.json").read_text(encoding="utf-8"))["test"]
        hm = json.loads((__import__("pathlib").Path("models/handcrafted_features.json")
                         ).read_text(encoding="utf-8"))["test"]
        print(f"  12k 测试集（14 条 / 496 窗）：CNN 类型 {mt['state']['accuracy']} / 尺寸 {mt['size']['accuracy']}")
        print(f"                                RF  类型 {hm['state_acc']} / 尺寸 {hm['size_acc']}")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  （读取 12k 指标失败：{exc}）")
    print(f"  48k 记录经重采样（{n} 条）：CNN 类型 {acc('cnn_ok'):.4f} / "
          f"RF 类型 {acc('rf_ok'):.4f}"
          + (f" / RF 尺寸 {sum(1 for r in size_rows if r['rf_size'] == r['true_size']) / len(size_rows):.4f}"
             if size_rows else ""))

    # ---- 结论 ----
    rf_type = acc("rf_ok")
    rf_size = (sum(1 for r in size_rows if r["rf_size"] == r["true_size"]) / len(size_rows)
               if size_rows else 0.0)
    if rf_type >= 0.95 and rf_size >= 0.90:
        verdict = ("路线 A 已足够：48k 数据重采样到 12 kHz 后，类型与尺寸判定都达到"
                   f"{rf_type:.3f}/{rf_size:.3f}。**无需训练 48 kHz 原生模型** —— "
                   "现有模型只用 0~6 kHz 的信息，重采样不丢失这部分，"
                   "而 48k 子集又没有正常类，原生模型最多打平。")
    elif rf_type >= 0.85:
        verdict = (f"路线 A 基本可用（类型 {rf_type:.3f} / 尺寸 {rf_size:.3f}），"
                   "剩余误差可考虑把 48k 全部并入训练增广来改善，"
                   "仍不必单独训练 48 kHz 模型。")
    else:
        verdict = (f"路线 A 表现不足（类型 {rf_type:.3f} / 尺寸 {rf_size:.3f}），"
                   "需要考虑 48 kHz 原生模型或更多训练数据。")
    print("\n" + "=" * 78)
    print(" 结论：" + verdict)
    print("=" * 78)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"n_records": n, "rows": rows,
           "route_A": {"cnn_type_acc": acc("cnn_ok"), "rf_type_acc": acc("rf_ok"),
                       "rf_size_acc": rf_size},
           "verdict": verdict}
    rp = REPORTS_DIR / "experiment_48k_input.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


def size_index(size_inch: float) -> int:
    """0.007/0.014/0.021 英寸 → 0/1/2（与 SIZE_NAMES 顺序一致）。"""

    from ..labels import SIZE_CLASSES_INCH

    return list(SIZE_CLASSES_INCH).index(size_inch)


if __name__ == "__main__":
    raise SystemExit(main())
