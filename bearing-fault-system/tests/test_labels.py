# -*- coding: utf-8 -*-
"""标签归一：这是"两条路径能不能比较"的地基，历史上一再出错。"""

import numpy as np
import pytest

from bfda.labels import VALID_SIZE_BY_STATE, mask_report, size_of_label, state_of_label


@pytest.mark.parametrize("raw,want", [
    (None, None), ("", None), ("  ", None),
    (2, "OR"), (np.int64(2), "OR"), ("2", "OR"), (" 2 ", "OR"),
    (2.0, "OR"), (2.5, None),
    ("OR@6", "OR"), ("OR@3", "OR"), ("OR", "OR"),
    ("Normal", "Normal"), ("IR", "IR"), ("Ball", "Ball"),
    (-1, None), (99, None),
])
def test_state_of_label(raw, want):
    assert state_of_label(raw) == want


def test_or_does_not_swallow_similar_words():
    # 曾经的 bug：startswith("OR") 把 "ORING" 误判成外圈
    assert state_of_label("ORING") != "OR"


@pytest.mark.parametrize("raw,want", [
    (0, "0.007 in"), ("1", "0.014 in"), (2, "0.021 in"), (3, "0.028 in"),
    (" 2 ", "0.021 in"),
])
def test_size_of_label(raw, want):
    assert size_of_label(raw) == want


def test_size_mask_declares_no_normal_size():
    assert VALID_SIZE_BY_STATE[0] == ()          # Normal 不输出尺寸


def test_mask_report_out_of_range_says_unknown():
    # 曾经的 bug：越界状态被套上"正常状态"的文案
    assert "正常" not in mask_report(4)
    assert "未知状态" in mask_report(4)
    assert "整数" in mask_report(3.9)
