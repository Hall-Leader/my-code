"""把 D15 的划分固化成**可复现的清单产物**（数据集重建第一步）。

产物：
    data/processed/dataset_manifest.json   每条记录的标签、载荷、转速、来源路径、
                                           窗口数，以及 train/test 归属与规则说明
    reports/dataset_plan.md               给人看的划分说明（直接可粘进交付文档）

为什么不落一个大的 .npz：
    1922 个窗口 × 4096 点 × float32 ≈ 31 MB —— 交给 git 不合适，而且**切窗口径一旦调整，
    npz 就得重建**，容易与代码脱节。清单只记"读哪个文件的哪一段、切成几个窗"，
    真正的波形由 `bfda.data.windows` 在训练时按清单流式读出。清单小、能 diff、可追溯。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda.data.build_manifest
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..config import CLASSES, PROCESSED_DIR, REPORTS_DIR, WINDOW, WINDOW_STEP
from .inventory import (
    BATCH_B_PATHS,
    RecordMeta,
    iter_12k_de_records,
    self_check,
    split_stratified,
)

SPLIT_RULE = (
    "以记录为最小不可分割单位（同记录的所有窗口只出现在一个集合）；"
    "按 (类型,尺寸) 分成单元，单元内按载荷排序后第 c 个单元取 load == c % 4 的那条进测试集。"
    "该规则不用随机数：16 个单元里每种载荷各被选中 4 次，测试集载荷分布均衡；"
    "每个 (类型,尺寸) 单元必有 1 条进测试集。"
)


def _rec_json(r: RecordMeta, split: str) -> dict:
    return {
        "record": r.record,
        "split": split,
        "state": r.state,
        "state_index": CLASSES.index(r.state),
        "kind": r.kind,
        "size_inch": r.size_inch,
        "load_hp": r.load,
        "rpm": r.rpm,
        "batch": r.batch,
        "n_de": r.n_de,
        "n_de_keys": r.n_de_keys,
        "windows": r.windows,
        "rel": r.rel,
        "path": str(r.path),
    }


def main() -> int:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    all_recs = list(iter_12k_de_records())
    problems = self_check(all_recs)
    if problems:
        print("!! 体检未通过，拒绝产出清单：")
        for p in problems:
            print("   -", p)
        return 1

    main_set = [r for r in all_recs if r.batch == "A"]
    batch_b = [r for r in all_recs if r.batch == "B"]
    train, test = split_stratified(main_set)

    manifest = {
        "schema": "bfda.dataset_manifest/1",
        "window": WINDOW,
        "window_step": WINDOW_STEP,
        "overlap_ratio": 0.0,
        "classes": CLASSES,
        "split_rule": SPLIT_RULE,
        "source_root": str(main_set[0].path.parents[3]) if main_set else "",
        "counts": {
            "all_records": len(all_recs),
            "main_records": len(main_set),
            "main_windows": sum(r.windows for r in main_set),
            "train_records": len(train),
            "train_windows": sum(r.windows for r in train),
            "test_records": len(test),
            "test_windows": sum(r.windows for r in test),
            "batch_b_records": len(batch_b),
            "batch_b_windows": sum(r.windows for r in batch_b),
        },
        "records": [_rec_json(r, "train") for r in train] + [_rec_json(r, "test") for r in test],
        "excluded_batch_b": [_rec_json(r, "excluded") for r in batch_b],
        "batch_b_paths": sorted(BATCH_B_PATHS),
        "notes": [
            "Batch-B（0.028 英寸 8 条，位于 12k 驱动端目录下的 Ball/0028 与 Inner Race/0028）："
            "不进训练也不进测试。**排除理由经复核修正**（原表述为「另一批次」，证据不足）——"
            "见 reports/open_questions_validation.json 的 q1_0028："
            "(a) 峰值/RMS 仅 4.7~5.8，而同类型 0.021 记录为 7.2~12.2；"
            "(b) 峭度 0.20~0.91（**比高斯还平滑**），而真实轴承故障为冲击性、峭度 4.4~5.5 —— "
            "排除饱和所致（饱和会抬高峭度、且实测无顶切平台）；"
            "(c) RMS 0.82~2.15 g，是同类型 0.021 记录的 4~17 倍，幅度关系不符合缺陷尺寸物理；"
            "(d) 无 RPM 字段，无法定转速，载荷不可知；"
            "(e) 喂入现有模型，故障类型判定 0/8 正确，且窗口一致率跨度 0.55~1.00。"
            "综合判断：不是同一测量口径的信号，混入会污染尺寸档（模型会把「极端幅值」当成尺寸线索）。",
            "正常基线 normal_1/normal_2 含多段记录，只取最后一段，避免同一条记录被数两遍。",
            "载荷来自 .mat 内的真实 RPM 字段反推（四档转速带 ~1796/~1772/~1749/~1723），"
            "不是从文件名猜的；Batch-B 无 RPM 字段，载荷记 -1。",
            "外圈三个位置标签由机理证据支持（见 reports/open_questions_validation.json 的 "
            "q2_or_position）：BPFO 包络谱幅值在 0.007 与 0.021 两个尺寸上**都以 Centered 最大**"
            "（0007: 15898 / 14018 / 4302；0021: 12319 / 5504 / 3730），"
            "符合「缺陷位于承载区（加速度计正下方 6 点钟）时冲击最强」"
            "⇒ Centered=@6 有数据支撑；Opposite=@12 与 Orthogonal=@3 属常规约定，"
            "缺少一手文档核对（联网查证未取得权威来源）。",
        ],
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    mp = PROCESSED_DIR / "dataset_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单已写：{mp}")

    c = manifest["counts"]
    lines = [
        "# 数据集划分说明（D15 口径，自动生成）",
        "",
        f"- 窗口长度 {WINDOW} 点 / 步长 {WINDOW_STEP}（**非重叠**，与报告 §1.3 的\"重叠率 50%\"不同，见决策记录 D8）",
        f"- 记录总数 {c['all_records']}（主集 {c['main_records']} + Batch-B {c['batch_b_records']}）",
        f"- **主集 {c['main_records']} 条 / {c['main_windows']} 窗口**",
        f"- train {c['train_records']} 条 / {c['train_windows']} 窗口"
        f"；test {c['test_records']} 条 / {c['test_windows']} 窗口"
        f"（{c['test_windows'] / c['main_windows']:.1%}）",
        f"- Batch-B {c['batch_b_records']} 条 / {c['batch_b_windows']} 窗口**剔除**，不进训练也不进测试",
        "",
        "## 划分规则",
        "",
        SPLIT_RULE,
        "",
        "## 测试集逐条明细",
        "",
        "| 来源路径 | 类型 | 尺寸 | 载荷 | rpm | 窗口 |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(test, key=lambda r: (r.kind, -1.0 if r.size_inch is None else r.size_inch)):
        lines.append(
            f"| `{r.rel}` | {r.kind} | {r.size_label} | {r.load} | "
            f"{r.rpm if r.rpm is not None else '—'} | {r.windows} |"
        )
    lines += [
        "",
        f"测试集载荷分布：{dict(Counter(r.load for r in test))}；"
        f"类型分布：{dict(Counter(r.kind for r in test))}",
        "",
        "## 训练集逐条明细",
        "",
        "| 来源路径 | 类型 | 尺寸 | 载荷 | rpm | 窗口 |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(train, key=lambda r: (r.kind, -1.0 if r.size_inch is None else r.size_inch, r.load)):
        lines.append(
            f"| `{r.rel}` | {r.kind} | {r.size_label} | {r.load} | "
            f"{r.rpm if r.rpm is not None else '—'} | {r.windows} |"
        )
    lines += [
        "",
        "## 剔除的 Batch-B（0.028 英寸）",
        "",
        "**排除理由（经复核修正）**：这批文件位于 12k 驱动端目录下，**不是另一个目录的数据**。",
        "排除依据是信号形态与训练分布不符，实测证据见 `reports/open_questions_validation.json`：",
        "",
        "| 判据 | 0.028 英寸（8 条） | 同类型 0.021 英寸（参照） |",
        "|---|---|---|",
        "| 峰值 / RMS | 4.7 ~ 5.8 | 7.2 ~ 12.2 |",
        "| 峭度 | **0.20 ~ 0.91**（比高斯还平滑） | 4.4 ~ 5.5（冲击性） |",
        "| RMS | 0.82 ~ 2.15 g | 0.14 ~ 0.53 g |",
        "| RPM 字段 | **无** | 有 |",
        "| 喂入现有模型的类型判定 | **0/8 正确** | 14/14 正确 |",
        "",
        "真实轴承故障是冲击性的（峭度远大于 3）；这批信号平滑且幅值高出 4~17 倍，",
        "并非饱和所致（饱和会抬高峭度，实测也无顶切平台）。",
        "结论：不是同一测量口径的信号，混入训练会污染尺寸档。",
        "",
        "| 来源路径 | 类型 | 尺寸 | 载荷 | rpm | 窗口 |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(batch_b, key=lambda r: r.rel):
        lines.append(
            f"| `{r.rel}` | {r.kind} | {r.size_label} | 未知 | — | {r.windows} |"
        )
    lines += ["", "> 剔除理由：见决策记录 §F2 与 §D15。", ""]
    rp = REPORTS_DIR / "dataset_plan.md"
    rp.write_text("\n".join(lines), encoding="utf-8")
    print(f"划分说明已写：{rp}")

    print(f"\n主集 {c['main_records']} 条 / {c['main_windows']} 窗口 "
          f"-> train {c['train_records']}/{c['train_windows']}，"
          f"test {c['test_records']}/{c['test_windows']}")
    print("test 载荷分布：", dict(Counter(r.load for r in test)))
    print("test 类型分布：", dict(Counter(r.kind for r in test)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
