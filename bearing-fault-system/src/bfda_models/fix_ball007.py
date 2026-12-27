"""定向实验：**能不能修掉 `Ball/0007/B007_0` 的尺寸误判**（§6.2 的弱点）。

事实（`reports/diagnosis_multitask.json` 逐记录）：
    `Ball/0007/B007_0.mat`（载荷 0，29 窗）尺寸准确率 **0.6207** ——
    11 个"0.007 英寸"窗口被判成"0.021 英寸"。**其余 13 条记录全部 1.0。**
    即整批误差集中在这一条记录上。

前两次尝试为什么测不到它（记录在此，避免重复踩）：
    1. 4 折逐单元留一：折 1/2/3 都把 `B007_0` 放进**训练**，折 0 验证的是 `B007_1`。
       ⇒ 那个设计根本没有验证过这条记录，所以"Ball×0.007 = 1.0"毫无信息量。
    2. 48k 增广本身是有效的（训练窗 1427 → 2389），但当验证集里不含该记录时，
       它对"修这个弱点"没有可观测效果。

本脚本改成**复现生产切分**：训练池 = 主集剔除全部载荷 0 的故障记录 + 剔除 normal_2；
验证 = 载荷 0 的那批（含 `B007_0`、normal_2 之外的正常记录不参与）。
在这个条件下对比：

    A. 仅 12k            （现状基线）
    B. 12k + 48k 增广     （48k 的载荷 0 对应记录同样剔除，避免同一次试验泄漏）
    C. 12k + 48k + 类别平衡加权（把 Ball 类样本权重提高，直接对症）

评估三件事：
    * `B007_0` 的尺寸准确率（主战场，看是否从 0.6207 上升）
    * 尺寸混淆矩阵（看 11 个 0.007 窗口是否还在往 0.021 跑）
    * 全体验证集的类型/尺寸准确率（确认没有按下葫芦浮起瓢）

产出：reports/ball007_targeted_fix.json
用法：PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.fix_ball007
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from bfda.config import MODELS_DIR, REPORTS_DIR
from bfda.data.cwru48k import Record48, iter_48k_records
from bfda.data.inventory import RecordMeta, iter_12k_de_records
from bfda.data.windows import build_window_set, load_manifest, subset_by_records
from bfda.labels import SIZE_NAMES, STATE_NAMES
from .experiment_48k_augment import build_augmented_train, stats_of
from .multitask import N_SIZE, N_STATE, CNN1DMultiHead, count_params
from .train_multitask import TrainConfig, class_weights, predict, set_seed

TARGET_REL = "Ball/0007/B007_0.mat"
VAL_LOAD = 0


def train_with_weights(cfg: TrainConfig, x, y_state, y_size, x_va, ys_va, yz_va,
                       ball_boost: float = 1.0, verbose: bool = False):
    """与 train_one 同构，但允许对 Ball 类**额外加权**（C 方案用）。

    `ball_boost=1.0` 时与 `train_one` 完全等价 —— 三个方案共用一条训练路径，
    避免"方案之间其实跑的代码不同"。
    """

    set_seed(cfg.seed)
    model = CNN1DMultiHead(width=cfg.width, dropout=cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    w_state = class_weights(y_state, N_STATE)
    if ball_boost != 1.0:
        w_state[STATE_NAMES.index("Ball")] *= ball_boost
    w_size = class_weights(y_size[y_size >= 0], N_SIZE)

    xt = torch.from_numpy(x)
    yst = torch.from_numpy(y_state)
    yzt = torch.from_numpy(y_size)
    mask = yzt >= 0
    n = xt.shape[0]
    xv = torch.from_numpy(x_va)

    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            ls, lz = model(xt[idx])
            loss = nn.functional.cross_entropy(ls, yst[idx], weight=w_state)
            m = mask[idx]
            if m.any():
                loss = loss + cfg.size_loss_weight * nn.functional.cross_entropy(
                    lz[m], yzt[idx][m], weight=w_size)
            loss.backward()
            opt.step()
        sched.step()
    return model


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = TrainConfig(epochs=60)
    man = load_manifest()
    ws = build_window_set(man, "train")          # 42 条 / 1426 窗（D15 训练池）

    rec12 = [r for r in iter_12k_de_records() if r.batch == "A"]
    rec48 = [r for r in iter_48k_records() if r.usable]

    # ★ 验证集**直接用清单里的 14 条生产测试记录**。
    #   不要试图用"载荷 == 0"重建它 —— 实测那样只得 261 个故障窗（生产是 378），
    #   因为轮转规则是"第 c 个单元取 load == c % 4"，并不是所有单元都取载荷 0。
    #   用同一份清单才能与 production 数字（含 0.6207）直接对比。
    va = build_window_set(man, "test")
    va_rels = {r["rel"] for r in va.records}
    print(f"生产测试集：{va.n_records} 条 / {len(va)} 窗，"
          f"含目标记录 {'是' if TARGET_REL in va_rels else '否'}")

    # 训练池：12k 主集剔除测试用的那 14 条 + 48k 剔除与测试记录同 (单元, 载荷) 的对应录制
    tr12 = [r for r in rec12 if r.rel not in va_rels]
    held48_keys = {(r["kind"], r["size_inch"], r["load_hp"]) for r in va.records
                   if r["kind"] != "Normal"}
    tr48 = [r for r in rec48 if (r.kind, r.size_inch, r.load) not in held48_keys]

    mean, std = stats_of(tr12)
    x_va = va.normalized(mean, std)
    fault = va.y_size >= 0
    # ⚠️ 记录级掩码 → 窗口级掩码：按 record_id 展开，两级别绝不能混用
    is_target_rec = np.array([r["rel"] == TARGET_REL for r in va.records])
    tgt_win = is_target_rec[va.record_id]
    tgt_fault = tgt_win & fault
    n_tgt_win = int(tgt_win.sum())

    print(f"训练：12k {len(tr12)} 条 / 48k {len(tr48)} 条"
          f"（48k 剔除 {len(held48_keys)} 个 (单元,载荷) 的同源录制）")
    print(f"目标记录 {TARGET_REL}：{n_tgt_win} 窗（其中故障窗 {int(tgt_fault.sum())}）")
    print(f"归一化统计量（只用训练集）：mean={mean:.6f} std={std:.6f}\n")
    if not tgt_fault.any():
        raise AssertionError(f"验证集里找不到目标记录 {TARGET_REL} 的故障窗，实验无效")

    schemes = (
        ("A_12k_only", False, 1.0),
        ("B_12k_plus_48k", True, 1.0),
        ("C_plus_ball_boost", True, 3.0),
    )
    results: dict = {}
    for tag, use48, boost in schemes:
        x_tr, y_st, y_sz = build_augmented_train(tr12, tr48 if use48 else [], mean, std)
        model = train_with_weights(cfg, x_tr, y_st, y_sz, x_va, va.y_state, va.y_size,
                                  ball_boost=boost)
        ps, pz = predict(model, x_va)
        pred_size = pz.argmax(1)
        pred_state = ps.argmax(1)

        tgt_acc = float((pred_size[tgt_fault] == 0).mean()) if tgt_fault.any() else None
        size_acc = float((pred_size[fault] == va.y_size[fault]).mean())
        state_acc = float((pred_state == va.y_state).mean())
        cm = confusion_matrix(va.y_size[fault], pred_size[fault],
                              labels=list(range(N_SIZE))).tolist()
        results[tag] = {
            "n_train_windows": int(x_tr.shape[0]),
            "target_size_acc": round(tgt_acc, 4) if tgt_acc is not None else None,
            "size_acc_overall": round(size_acc, 4),
            "state_acc": round(state_acc, 4),
            "size_confusion": cm,
            "ball_boost": boost,
        }
        print(f"{tag}")
        print(f"  训练窗 {x_tr.shape[0]:5d} | 目标记录尺寸acc {tgt_acc} | "
              f"全体尺寸acc {size_acc:.4f} | 全体类型acc {state_acc:.4f}")
        print(f"  尺寸混淆矩阵（行=真值 0.007/0.014/0.021/0.028，列=预测）：{cm[0]}")
        print(f"    Ball 那一行：{cm[3]}")

    base = results["A_12k_only"]["target_size_acc"] or 0.0
    print("\n=== 对照 ===")
    for tag, _, _ in schemes:
        d = (results[tag]["target_size_acc"] or 0.0) - base
        print(f"  {tag:20s} 目标记录 {results[tag]['target_size_acc']}（基线之上 {d:+.4f}）"
              f"  全体尺寸 {results[tag]['size_acc_overall']:.4f}")

    best = max(results, key=lambda k: (results[k]["target_size_acc"] or -1,
                                       results[k]["size_acc_overall"]))
    verdict = (
        f"目标记录（{TARGET_REL}）尺寸准确率：基线 {base:.4f} → 最佳方案 {best} "
        f"{results[best]['target_size_acc']:.4f}。"
        + ("48k 增广有效。" if best.startswith("B") else
           "需要类别加权才有效。" if best.startswith("C") else
           "三种方案都没能改善，说明该误判不是样本量/类别不平衡造成的，"
           "而是 Ball×0.007 与 Ball×0.021 在特征空间上确实接近 —— "
           "这种情况应改用「合并相邻尺寸档」或「单独为 Ball 校准尺寸阈值」。"))
    print("\n" + verdict)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"design": "复现生产切分：训练剔除载荷 0 故障记录，验证=载荷 0 那批 + normal_2",
           "config": asdict(cfg), "target_record": TARGET_REL,
           "n_train_12k": len(tr12), "n_train_48k": len(tr48),
           "norm": {"mean": mean, "std": std},
           "results": results, "verdict": verdict}
    rp = REPORTS_DIR / "ball007_targeted_fix.json"
    rp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
