"""清点：用户给的整个 CWRU 目录里，哪些文件进了训练池，哪些没有、为什么。

这类"数据用了多少 / 为什么没用"的问题，靠回忆答一定会错（本项目就错过一次：
把 `Ball/0028`、`Inner Race/0028` 说成"另一批次已剔除"，实际它们在 12k 驱动端目录里，
只是被判为异常批次而未进池）。所以做成可复跑的清点脚本，每次都用盘上真实文件对账。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda.data.coverage
产物：reports/dataset_coverage.json + 控制台表格
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..config import CWRU_ROOT, PROCESSED_DIR, REPORTS_DIR

# 四个子集的判定：看路径里含哪一段
SUBSET_KEYS = [
    ("12k 驱动端", "12k Drive End Bearing Fault Data"),
    ("12k 风扇端", "12k Fan End Bearing Fault Data"),
    ("48k 驱动端", "48k Drive End Bearing Fault Data"),
    ("正常基线", "Normal Baseline"),
]


def subset_of(rel: str) -> str:
    for name, key in SUBSET_KEYS:
        if key in rel:
            return name
    return "其他"


def cell_of(rel: str) -> tuple[str, str]:
    """从相对路径推出 (类型, 尺寸) 单元名，用于展示覆盖矩阵。"""

    parts = Path(rel).parts
    stem = Path(rel).stem
    size = "—"
    for p in parts:
        if p.isdigit() and len(p) == 4:
            size = f"0.{p[-3:]}"
    kind = "Normal"
    if "Ball" in parts:
        kind = "Ball"
    elif "Inner Race" in parts:
        kind = "IR"
    elif "Outer Race" in parts:
        pos = {"Centered": "@6", "Opposite": "@12", "Orthogonal": "@3"}
        idx = parts.index("Outer Race")
        kind = "OR" + pos.get(parts[idx + 1], "?") if idx + 1 < len(parts) else "OR?"
    if stem.startswith("B") and size == "—":
        size = f"0.{stem[1:4]}"
    if stem.startswith("IR") and size == "—":
        size = f"0.{stem[2:5]}"
    if stem.startswith("OR") and size == "—":
        size = f"0.{stem[2:5]}"
    return kind, size


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    man = json.loads((PROCESSED_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    used = {r["rel"]: r for r in man["records"]}
    batch_b = {Path(p).name for p in man.get("batch_b_paths", [])}
    batch_b_rels = {r["rel"] for r in man.get("excluded_batch_b", []) if isinstance(r, dict)}

    all_files = sorted(p for p in CWRU_ROOT.rglob("*.mat"))
    print(f"原始目录：{CWRU_ROOT}")
    print(f"共 {len(all_files)} 个 .mat\n")

    # ---- 按子集统计 ----
    per_subset: dict[str, dict] = defaultdict(lambda: {"total": 0, "used": 0, "train": 0, "test": 0})
    not_used: list[tuple[str, str, str]] = []          # (子集, 相对路径, 原因)

    # 48k 侧：哪些进了增广训练池
    try:
        from .cwru48k import iter_48k_records
        rec48 = {r.rel: r for r in iter_48k_records()}
    except Exception:
        rec48 = {}

    rel_by_path = {str(Path(r["path"]).resolve()): r for r in man["records"]}

    for p in all_files:
        rel_in_root = p.relative_to(CWRU_ROOT).as_posix()
        sub = subset_of(rel_in_root)
        per_subset[sub]["total"] += 1

        rec = rel_by_path.get(str(p.resolve()))
        if rec is not None:
            per_subset[sub]["used"] += 1
            per_subset[sub][rec["split"]] += 1
            continue

        # 48k：按 (类型,尺寸,载荷) 是否与测试记录同源判断
        if sub == "48k 驱动端":
            key = next((k for k in rec48 if k.endswith(p.relative_to(
                CWRU_ROOT / "48k Drive End Bearing Fault Data").as_posix())), None)
            r48 = rec48.get(p.relative_to(CWRU_ROOT / "48k Drive End Bearing Fault Data").as_posix())
            if r48 is not None and r48.usable:
                held = {(x["kind"], x["size_inch"], x["load_hp"]) for x in man["records"]
                        if x["split"] == "test" and x["kind"] != "Normal"}
                if (r48.kind, r48.size_inch, r48.load) in held:
                    not_used.append((sub, rel_in_root, "与测试记录同源（同类型/尺寸/载荷），留出防泄漏"))
                else:
                    per_subset[sub]["used"] += 1
                    per_subset[sub]["train"] += 1
                    continue
            else:
                not_used.append((sub, rel_in_root,
                                 f"抽取到 12 kHz 后不足 5 个窗（{r48.n_dec if r48 else '?'} 点）"))
            continue

        if p.name in batch_b:
            not_used.append((sub, rel_in_root,
                             "判为异常批次：峰值/RMS 4.7~5.8、峭度 0.20~0.91（比高斯还平滑）"
                             "且无 RPM 字段，与同类型 0.021 记录（峭度 4.4~5.5）形态矛盾；"
                             "模型类型判定 0/8"))
        elif sub == "12k 风扇端":
            not_used.append((sub, rel_in_root,
                             "**项目范围外**：风扇端（FE）测点，模型只用驱动端 DE"))
        else:
            not_used.append((sub, rel_in_root, "未进入清单（见 build_manifest 的筛选规则）"))

    print("=== 按子集 ===")
    print(f"{'子集':<12s} {'文件数':>6s} {'进池':>6s} {'训练':>6s} {'测试':>6s} {'未用':>6s}")
    for name, _ in SUBSET_KEYS:
        s = per_subset.get(name)
        if not s:
            continue
        print(f"{name:<12s} {s['total']:6d} {s['used']:6d} {s['train']:6d} {s['test']:6d} "
              f"{s['total'] - s['used']:6d}")
    tot = sum(s["total"] for s in per_subset.values())
    used_tot = sum(s["used"] for s in per_subset.values())
    print(f"{'合计':<12s} {tot:6d} {used_tot:6d} "
          f"{sum(s['train'] for s in per_subset.values()):6d} "
          f"{sum(s['test'] for s in per_subset.values()):6d} {tot - used_tot:6d}")

    # ---- 未用的原因归类 ----
    print("\n=== 未使用的原因（按数量）===")
    reasons = Counter(r for _, _, r in not_used)
    for reason, n in reasons.most_common():
        print(f"  {n:4d} 个 —— {reason}")
    print("\n  ⚠️ 其中「12k 风扇端」为**项目范围外**（用户 2026-10-15 明确要求不用）：")
    print("     模型只吃驱动端 DE 通道；混入风扇端会把推理契约变成"
          "「必须同时提供 DE 与 FE 两路」，")
    print("     而换来的只是 2 个 (类型,尺寸) 格的描述性覆盖，不划算。")
    print("     软件运行时也不会读取风扇端目录（自检里的「范围断言」每次都会核对）。")

    print("\n=== 未使用文件（按子集）===")
    by_sub = defaultdict(list)
    for sub, rel, why in not_used:
        by_sub[sub].append((rel, why))
    for sub in [n for n, _ in SUBSET_KEYS]:
        if sub not in by_sub:
            continue
        print(f"  [{sub}] {len(by_sub[sub])} 个")
        for rel, why in by_sub[sub][:4]:
            print(f"      {rel}")
        if len(by_sub[sub]) > 4:
            print(f"      …… 其余 {len(by_sub[sub]) - 4} 个同类")

    # ---- 覆盖矩阵 ----
    print("\n=== (类型, 尺寸) 覆盖 × 数据子集 ===")
    mat: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for sub, rel, _ in not_used:
        k = cell_of(rel)
        mat[k][sub] += 1
    for rel, rec in used.items():
        k = (rec["kind"], "—" if rec["size_inch"] is None else f"0.{int(rec['size_inch'] * 1000):03d}")
        mat[k]["已在训练池(12k)"] += 1
    for r in rec48.values() if rec48 else []:
        if r.usable:
            mat[(r.kind, "—" if r.size_inch is None else f"0.{int(r.size_inch * 1000):03d}")][
                "已在训练池(48k)"] += 1

    cols = ["已在训练池(12k)", "已在训练池(48k)", "12k 风扇端", "48k 驱动端", "12k 驱动端", "正常基线"]
    print(f"{'类型/尺寸':<14s} " + " ".join(f"{c:>16s}" for c in cols))
    for k in sorted(mat, key=lambda x: (x[0], x[1])):
        row = mat[k]
        if not any(row.get(c) for c in cols):
            continue
        print(f"{k[0] + ' ' + k[1]:<14s} " + " ".join(
            f"{row.get(c, 0) if row.get(c) else '':>16}" for c in cols))

    out = {
        "source_root": str(CWRU_ROOT),
        "total_files": tot,
        "used_files": used_tot,
        "per_subset": {k: dict(v) for k, v in per_subset.items()},
        "reasons": dict(reasons),
        "not_used": [{"subset": s, "rel": r, "reason": w} for s, r, w in not_used],
        "training_pool": {
            "12k_records": man["counts"]["train_records"],
            "12k_windows": man["counts"]["train_windows"],
            "48k_records": sum(1 for r in rec48.values() if r.usable) - len(
                {(x["kind"], x["size_inch"], x["load_hp"]) for x in man["records"]
                 if x["split"] == "test" and x["kind"] != "Normal"}),
            "note": "48k 侧数量以 augment_48k.added_records 为准（同源录制已留出）",
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / "dataset_coverage.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
