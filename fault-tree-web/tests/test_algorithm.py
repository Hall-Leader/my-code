# -*- coding: utf-8 -*-
"""
算法回归测试（对应代码审阅 第五节“算法回归测试”）。

固定 README 第 7 节的示例：
    T = X1*X2 + X3*X4, q = 0.10 / 0.20 / 0.30 / 0.40
验证最小割集、最小径集、顶事件概率、概率重要度、关键重要度、结构重要度，
并验证复杂度硬上限会以 ModelError 返回而不是拖死请求。
"""
from __future__ import annotations

import copy
import math

import pytest

import fta_algorithm as algo
from fta_model import ModelError, make_demo_model, missing_basic_events


def _demo() -> dict:
    return copy.deepcopy(make_demo_model())


def _values(mapping):
    return {k: algo._dfmt(v) for k, v in mapping.items()}


def test_min_cut_sets_match_readme():
    cuts = algo.min_cut_sets(_demo())
    assert cuts == ["X1*X2", "X3*X4"]


def test_all_cut_sets_match_readme():
    all_cuts = algo.all_cut_sets(_demo())
    assert "X1*X2" in all_cuts
    assert "X3*X4" in all_cuts


def test_min_path_sets_match_readme():
    paths = algo.min_path_sets(_demo())
    assert paths == ["X1*X3", "X1*X4", "X2*X3", "X2*X4"]


def test_top_event_probability_is_0_1376():
    prob = algo.top_event_probability(_demo())
    assert algo._dfmt(prob) == "0.1376"


def test_probability_importance_matches_readme():
    ig = _values(algo.probability_importance(_demo()))
    expected = {"X1": "0.176", "X2": "0.088", "X3": "0.392", "X4": "0.294"}
    assert ig == expected


def test_critical_importance_matches_readme():
    ic = algo.critical_importance(_demo())
    values = _values(ic)
    # README: X3 = X4 = 0.854651..., X1 = X2 = 0.127906...
    assert math.isclose(float(values["X3"]), 0.854651162790697, rel_tol=1e-12)
    assert math.isclose(float(values["X4"]), 0.854651162790697, rel_tol=1e-12)
    assert math.isclose(float(values["X1"]), 0.127906976744186, rel_tol=1e-12)
    assert math.isclose(float(values["X2"]), 0.127906976744186, rel_tol=1e-12)
    # 相同结构的两组底事件在 15 位有效数字内应一致
    assert values["X3"][:18] == values["X4"][:18]


def test_structure_importance_chain_matches_readme():
    chain = algo.structure_importance_chain(_demo())
    assert chain == "I(X4)=I(X3)=I(X2)=I(X1)"


def test_structure_importance_numeric():
    numeric = algo.numeric_structure_importance(_demo())
    # 固定其余三个变量，仅当 X2=1 且 X3X4=0 时翻转 X1 会改变顶事件，共 3 种组合：
    # I_phi(X1) = 3 / 2^(4-1) = 3/8 = 0.375（四个底事件同值）。
    for event in ("X1", "X2", "X3", "X4"):
        assert numeric[event] == "3/8 = 0.375"


def test_truth_table_truncation():
    tt = algo.truth_table(_demo(), max_rows=4)
    assert tt["truncated"] is True
    assert len(tt["rows"]) == 4
    assert tt["events"] == ["X1", "X2", "X3", "X4"]


def test_missing_probability_reported():
    model = _demo()
    for node in model["nodes"]:
        if node["type"] == "basic" and node["id"] == "X1":
            node["probability"] = None
    missing = missing_basic_events(model)
    assert [b["id"] for b in missing] == ["X1"]


def test_combination_budget_rejects_large_tree(monkeypatch):
    monkeypatch.setattr(algo, "MAX_COMBINATION_SETS", 1)
    with pytest.raises(ModelError, match="超过上限"):
        algo.top_probability_by_cut_sets(_demo(), algo.min_cut_sets(_demo()))


def test_expansion_budget_rejects_large_tree(monkeypatch):
    monkeypatch.setattr(algo, "MAX_CUT_SET_TERMS", 1)
    with pytest.raises(ModelError, match="展开项数超过上限"):
        algo.min_cut_sets(_demo())


def test_importance_budget_respects_basic_count(monkeypatch):
    monkeypatch.setattr(algo, "MAX_COMBINATION_WORK", 10)
    with pytest.raises(ModelError, match="计算量超过上限"):
        algo.probability_importance(_demo())
