# -*- coding: utf-8 -*-
"""
故障树模型校验测试（对应代码审阅 第五节“后端模型测试”）。

覆盖：空模型、重复 id、多父节点、环、孤立节点、非法坐标、
非法概率、非法事件编号、共因底事件、规模上限。
"""
from __future__ import annotations

import copy

import pytest

import fta_model
from fta_model import ModelError, make_demo_model, normalize_model


def _demo() -> dict:
    return copy.deepcopy(make_demo_model())


def _node(model: dict, node_id: str) -> dict:
    return next(n for n in model["nodes"] if n["id"] == node_id)


def test_demo_model_is_valid():
    model = make_demo_model()
    assert model["top"] == "T0"
    assert len([n for n in model["nodes"] if n["type"] == "basic"]) == 4


def test_empty_model_rejected():
    with pytest.raises(ModelError):
        normalize_model({"top": "T", "nodes": [], "edges": []})


def test_non_dict_model_rejected():
    with pytest.raises(ModelError):
        normalize_model("not a model")  # type: ignore[arg-type]


def test_duplicate_node_id_rejected():
    model = _demo()
    model["nodes"].append(dict(_node(model, "X1")))
    with pytest.raises(ModelError, match="id 重复"):
        normalize_model(model)


def test_multiple_parents_rejected():
    model = _demo()
    model["edges"].append({"from": "M2", "to": "X1"})
    with pytest.raises(ModelError, match="多个父节点"):
        normalize_model(model)


def test_cycle_rejected():
    model = _demo()
    # 中间事件指回顶事件：T0 -> M1 -> T0 形成环（底事件不能带子节点，所以用中间事件造环）
    model["edges"].append({"from": "M1", "to": "T0"})
    with pytest.raises(ModelError, match="环"):
        normalize_model(model)


def test_isolated_node_rejected():
    model = _demo()
    model["nodes"].append({"id": "X99", "name": "孤立", "type": "basic", "x": 1, "y": 1})
    with pytest.raises(ModelError, match="孤立"):
        normalize_model(model)


def test_basic_cannot_have_children():
    model = _demo()
    model["nodes"].append({"id": "X98", "name": "子", "type": "basic", "x": 1, "y": 1})
    model["edges"].append({"from": "X1", "to": "X98"})
    with pytest.raises(ModelError, match="不能带有子节点"):
        normalize_model(model)


@pytest.mark.parametrize("bad", ["abc", "", None, float("nan"), float("inf"), 1e12])
def test_invalid_coordinate_rejected(bad):
    model = _demo()
    _node(model, "X1")["x"] = bad
    with pytest.raises(ModelError):
        normalize_model(model)


@pytest.mark.parametrize("bad", ["abc", 1.5, -0.1, "0.5.6", True])
def test_invalid_probability_rejected(bad):
    model = _demo()
    _node(model, "X1")["probability"] = bad
    _node(model, "X1")["prob_known"] = True
    with pytest.raises(ModelError):
        normalize_model(model)


@pytest.mark.parametrize("bad", ["Xfoo", "M1", "X1*X2", "X", "X1)"])
def test_invalid_basic_event_id_rejected(bad):
    model = _demo()
    _node(model, "X1")["event_id"] = bad
    with pytest.raises(ModelError):
        normalize_model(model)


def test_invalid_gate_event_id_rejected():
    model = _demo()
    _node(model, "M1")["event_id"] = "M1+X2"
    with pytest.raises(ModelError):
        normalize_model(model)


def test_control_characters_removed_from_name():
    model = _demo()
    _node(model, "X1")["name"] = "底\x00事\x1f件\nX1"
    normalized = normalize_model(model)
    name = next(n["name"] for n in normalized["nodes"] if n["event_id"] == "X1")
    assert "\x00" not in name and "\n" not in name


def test_node_limit_enforced(monkeypatch):
    monkeypatch.setattr(fta_model, "MAX_NODES", 5)
    with pytest.raises(ModelError, match="节点数"):
        normalize_model(_demo())


def test_children_per_gate_limit_enforced(monkeypatch):
    monkeypatch.setattr(fta_model, "MAX_CHILDREN_PER_GATE", 1)
    with pytest.raises(ModelError, match="子事件数"):
        normalize_model(_demo())


def test_common_cause_shares_probability():
    model = _demo()
    # 把 X2 改成与 X1 相同的底事件编号：形成共因事件
    _node(model, "X2")["event_id"] = "X1"
    _node(model, "X2")["probability"] = 0.99
    normalized = normalize_model(model)
    group = [n for n in normalized["nodes"] if n.get("event_id") == "X1"]
    assert len(group) == 2
    assert all(n.get("common_cause") for n in group)
    assert group[0]["probability"] == group[1]["probability"]


def test_probability_defaults_to_unknown():
    model = _demo()
    del _node(model, "X1")["probability"]
    normalized = normalize_model(model)
    node = next(n for n in normalized["nodes"] if n["event_id"] == "X1")
    assert node["probability"] is None
    assert node["prob_known"] is True  # 未显式关闭时沿用旧语义
