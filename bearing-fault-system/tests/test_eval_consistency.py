# -*- coding: utf-8 -*-
"""eval_consistency 的回归测试：类别计数与混淆矩阵必须同源于 y_true。

背景：论文 1.1 的测试集构成曾误用混淆矩阵的**预测列和**，导致与图3 的真实行和
不一致（内圈 89/外圈 202 被写成 88/203）。本测试锁住三个不变量：
行和 == 真实计数、列和 == 预测计数、对角和 == 判对数。
"""
from __future__ import annotations

import numpy as np
import pytest

from bfda_models.eval_consistency import CONFUSION_AXES, state_eval_block

NAMES = ["正常", "内圈", "外圈", "滚动体"]


def _build(truth_counts, err=()):
    """按真实类别窗口数构造 (y_true, y_pred)，err 为 [(真实类, 预测类, 窗数)]。"""
    yt, yp = [], []
    for i, n in enumerate(truth_counts):
        yt += [i] * n
        yp += [i] * n
    for t, p, k in err:
        hits = [j for j, (a, b) in enumerate(zip(yt, yp)) if a == t and b == t][:k]
        for j in hits:
            yp[j] = p
    return np.array(yt), np.array(yp)


def test_class_counts_come_from_y_true_not_matrix():
    yt, yp = _build([118, 89, 202, 87], [(2, 1, 1)])
    blk = state_eval_block(yt, yp, 4, NAMES)

    # 真实构成（论文 1.1 只能取这一项）
    assert blk["class_counts_true"] == [118, 89, 202, 87]
    # 预测构成与真实构成不同 —— 这正是当初读反的那一列
    assert blk["class_counts_pred"] == [118, 90, 201, 87]
    assert blk["class_counts_true"] != blk["class_counts_pred"]


def test_confusion_axes_are_true_rows_pred_cols():
    yt, yp = _build([118, 89, 202, 87], [(2, 1, 1)])
    blk = state_eval_block(yt, yp, 4, NAMES)

    assert blk["confusion_axes"] == CONFUSION_AXES
    cm = np.asarray(blk["confusion"])
    # 行和 = 真实、列和 = 预测
    assert cm.sum(1).tolist() == blk["class_counts_true"]
    assert cm.sum(0).tolist() == blk["class_counts_pred"]
    # 唯一误判落在「真实外圈 → 预测内圈」
    assert cm[2, 1] == 1
    assert cm[2, 2] == 201


def test_n_correct_matches_trace_and_repo_value():
    """判对数必须等于对角和；本例应与 results/independent_calibration.json 的
    n_correct_cnn=495 一致。"""
    yt, yp = _build([118, 89, 202, 87], [(2, 1, 1)])
    blk = state_eval_block(yt, yp, 4, NAMES)

    assert int(np.trace(np.asarray(blk["confusion"]))) == blk["n_correct"] == 495
    assert blk["n_windows"] == 496
    assert blk["accuracy"] == round(495 / 496, 4)


def test_perfect_prediction_has_zero_off_diagonal():
    yt, yp = _build([10, 20, 30, 40])
    blk = state_eval_block(yt, yp, 4, NAMES)
    cm = np.asarray(blk["confusion"])
    assert cm.sum() - np.trace(cm) == 0
    assert blk["n_correct"] == blk["n_windows"] == 100


def test_missing_class_still_reports_full_label_space():
    """某档位在测试集里没有样本时，计数为 0 但标签空间不变。"""
    yt, yp = _build([5, 0, 7, 0])
    blk = state_eval_block(yt, yp, 4, NAMES)
    assert blk["class_counts_true"] == [5, 0, 7, 0]
    assert len(blk["labels"]) == 4
    assert np.asarray(blk["confusion"]).shape == (4, 4)


@pytest.mark.parametrize(
    "bad_true, bad_pred",
    [
        ([0, 1, 2], [0, 1]),          # 长度不一致
        ([0, 1, 4], [0, 1, 2]),       # y_true 越界
        ([0, 1, 2], [0, 1, -1]),      # y_pred 越界
    ],
)
def test_rejects_inconsistent_inputs(bad_true, bad_pred):
    with pytest.raises(ValueError):
        state_eval_block(np.array(bad_true), np.array(bad_pred), 4, NAMES)


def test_rejects_label_name_count_mismatch():
    yt, yp = _build([1, 1, 1, 1])
    with pytest.raises(ValueError):
        state_eval_block(yt, yp, 4, ["正常", "内圈", "外圈"])
