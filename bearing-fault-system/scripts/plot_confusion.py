# -*- coding: utf-8 -*-
"""由评估报告 JSON 渲染类型混淆矩阵（图3）。

用法（项目根目录）：
    PYTHONPATH=src .venv/Scripts/python.exe scripts/plot_confusion.py \
        --report reports/<train_multitask 输出>.json --out figures/fig3_confusion.png

为什么要单独一个脚本：论文图3 当初是临时画的，与报告里的 y_true 口径脱了节
（内圈对角被写成 88、外圈对角被写成 202，即误用了预测列和）。本脚本只认
报告里的 class_counts_true 与 confusion，渲染前再断言一次行和对齐，
任何不一致直接退出、非零返回，不会产出一张错的图。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_state_block(report_path: Path) -> dict:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    try:
        return data["test"]["state"]
    except KeyError as exc:
        raise SystemExit(f"报告里找不到 test.state：{report_path}") from exc


def verify(state: dict) -> tuple[list[str], np.ndarray]:
    labels = list(state["labels"])
    cm = np.asarray(state["confusion"], dtype=np.int64)

    for key in ("class_counts_true", "class_counts_pred", "n_correct", "confusion_axes"):
        if key not in state:
            raise SystemExit(
                f"报告缺少字段 {key}；请先给 train_multitask.evaluate() 打上 "
                "eval_consistency.state_eval_block() 补丁。"
            )

    if cm.shape != (len(labels), len(labels)):
        raise SystemExit(f"混淆矩阵形状 {cm.shape} 与标签数 {len(labels)} 不符")
    if cm.sum(1).tolist() != list(state["class_counts_true"]):
        raise SystemExit(
            "行和 != class_counts_true（%s vs %s）——矩阵被转置或抄错，拒绝出图"
            % (cm.sum(1).tolist(), list(state["class_counts_true"]))
        )
    if cm.sum(0).tolist() != list(state["class_counts_pred"]):
        raise SystemExit("列和 != class_counts_pred，拒绝出图")
    if int(np.trace(cm)) != int(state["n_correct"]):
        raise SystemExit("对角和 != n_correct，拒绝出图")
    if int(cm.sum()) != int(state["n_windows"]):
        raise SystemExit("元素和 != n_windows，拒绝出图")
    return labels, cm


def render(labels: list[str], cm: np.ndarray, out: Path, dpi: int = 160) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.9, 6.27), dpi=dpi)
    vmax = max(205, int(cm.max()) + 4)
    im = ax.imshow(cm, cmap="gray_r", vmin=0, vmax=vmax)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=17)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=17)
    ax.set_xlabel("预测类别", fontsize=18)
    ax.set_ylabel("真实类别", fontsize=18)
    ax.tick_params(length=6, width=1.2)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=19,
                    color="white" if v > vmax * 0.5 else "black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("窗口数", fontsize=16)
    cbar.ax.tick_params(labelsize=15)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args()

    state = load_state_block(args.report)
    labels, cm = verify(state)
    render(labels, cm, args.out, args.dpi)

    print(f"真实类别构成（论文 1.1 只能取这一行）：{dict(zip(labels, cm.sum(1).tolist()))}")
    print(f"预测类别构成（仅供对照，不要写进数据构成）：{dict(zip(labels, cm.sum(0).tolist()))}")
    print(f"判对 {int(np.trace(cm))} / {int(cm.sum())}，写出：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
