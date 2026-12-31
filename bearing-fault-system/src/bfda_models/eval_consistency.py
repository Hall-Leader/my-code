# -*- coding: utf-8 -*-
"""把「类别分布 / 混淆矩阵 / 判对数」锁死在同一个 y_true 上。

背景：论文 1.1 的测试集构成（正常118、内圈89、外圈202、滚动体87）与图3 的
混淆矩阵对不上——图3 把内圈对角写成 88、外圈对角写成 202，等于把**预测列和**
当成了真实行和。根因是类别计数没有从 y_true 直接导出，只能靠对混淆矩阵求和
得到，而求和轴选错不会有任何报错。

本模块提供唯一入口 state_eval_block()：
  * 类别计数一律 np.bincount(y_true)，不经过混淆矩阵；
  * 混淆矩阵固定「行=真实类别、列=预测类别」；
  * 行和/列和/对角和三项互相断言，任何一项对不上直接抛错，
    不让错误数字流进报告 JSON、更不会流进论文。

只依赖 numpy（刻意不引入 sklearn，避免多一个会漂移的外部实现）。
"""
from __future__ import annotations

import numpy as np

CONFUSION_AXES = "行=真实类别，列=预测类别"


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """行=真实、列=预测 的混淆矩阵（等价于 sklearn.metrics.confusion_matrix）。"""
    idx = y_true * n_classes + y_pred
    flat = np.bincount(idx, minlength=n_classes * n_classes)
    return flat.reshape(n_classes, n_classes)


def state_eval_block(y_true, y_pred, n_classes: int, names) -> dict:
    """由 y_true 派生全部类型级指标，并强制自洽。

    Parameters
    ----------
    y_true, y_pred : array-like of int
        真实标签与预测标签（窗口级）。
    n_classes : int
        类别数（含被屏蔽的档位，如尺寸头的 0.028）。
    names : sequence of str
        类别显示名，长度须等于 n_classes。
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    names = list(names)

    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true/y_pred 长度不一致：{len(y_true)} vs {len(y_pred)}")
    if len(names) != n_classes:
        raise ValueError(f"names 长度 {len(names)} != n_classes {n_classes}")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= n_classes):
        raise ValueError("y_true 出现越界标签")
    if y_pred.size and (y_pred.min() < 0 or y_pred.max() >= n_classes):
        raise ValueError("y_pred 出现越界标签")

    cm = _confusion(y_true, y_pred, n_classes)
    counts_true = np.bincount(y_true, minlength=n_classes)
    counts_pred = np.bincount(y_pred, minlength=n_classes)
    n_correct = int((y_pred == y_true).sum())

    # —— 硬约束：三项必须互相吻合，否则说明矩阵被转置或抄错 ——
    if cm.shape != (n_classes, n_classes):
        raise AssertionError(f"混淆矩阵形状异常：{cm.shape}")
    if cm.sum(1).tolist() != counts_true.tolist():
        raise AssertionError(
            "混淆矩阵行和 != 真实类别计数（行和=%s, y_true=%s）"
            % (cm.sum(1).tolist(), counts_true.tolist())
        )
    if cm.sum(0).tolist() != counts_pred.tolist():
        raise AssertionError(
            "混淆矩阵列和 != 预测类别计数（列和=%s, y_pred=%s）"
            % (cm.sum(0).tolist(), counts_pred.tolist())
        )
    if int(np.trace(cm)) != n_correct:
        raise AssertionError(
            "混淆矩阵对角和 != 判对窗口数（对角和=%d, n_correct=%d）"
            % (int(np.trace(cm)), n_correct)
        )
    if int(cm.sum()) != int(y_true.size):
        raise AssertionError("混淆矩阵元素和 != 窗口总数")

    n = int(y_true.size)
    return {
        "labels": names,
        "confusion": cm.tolist(),
        "confusion_axes": CONFUSION_AXES,
        # 论文 1.1 的测试集构成只能取这个字段，不要再对 confusion 求和
        "class_counts_true": counts_true.tolist(),
        "class_counts_pred": counts_pred.tolist(),
        "n_windows": n,
        "n_correct": n_correct,
        "accuracy": round(n_correct / n, 4) if n else None,
    }
