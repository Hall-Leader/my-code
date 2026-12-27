# -*- coding: utf-8 -*-
"""
================================================================================
【模块】故障树数据模型（输入代码 / 建模代码）
--------------------------------------------------------------------------------
本模块定义网页编辑器与后端算法共享的故障树 JSON 结构，并负责**严格校验**
前端提交的数据，保证非法输入以 ModelError（HTTP 400）返回，而不是让计算
代码抛出 ValueError / TypeError 变成 HTTP 500。

JSON 结构说明：
{
  "top": "T",                                  # 顶事件内部 id
  "nodes": [
    {"id":"T",   "name":"顶上事件", "type":"top",
     "gate":"OR", "x":400, "y":60},            # 顶事件/中间事件带逻辑门
    {"id":"M1",  "name":"中间事件", "type":"middle",
     "gate":"AND", "x":250, "y":200},
    {"id":"X1",  "name":"底事件1",  "type":"basic",
     "event_id":"X1", "x":150, "y":380, "probability":0.01,
     "prob_known": true}                       # prob_known=false 表示图片未给出概率
  ],
  "edges": [{"from":"T","to":"M1"}, ...]        # 逻辑门事件 -> 子事件内部 id
}

共因底事件表示：
  同一个 X22 可出现在多个父事件下，每个物理图元有唯一的内部 id（例如
  X22、X22__2），但它们都写 event_id:"X22"。算法与概率只认 event_id。

【校验与上限】（对应代码审阅 第 6、7 项）
  - 节点数 / 边数 / 底事件数 / 单个门子节点数 / 节点 id 与名称长度；
  - 坐标必须是有限数值，超出 MAX_COORD 直接拒绝；
  - 底事件编号必须是 X + 数字（算法 order_cut_set 会对编号做 int() 解析）；
  - 顶/中间事件编号必须是字母开头、只含字母数字下划线，避免注入布尔表达式；
  - 所有非法输入统一抛 ModelError。
================================================================================
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional

try:  # 允许通过环境变量调整上限（便于嵌入式 / 测试环境）
    from security import env_int
except Exception:  # pragma: no cover —— 极端情况下退化为内置默认值
    def env_int(name: str, default: int, minimum: int = 0) -> int:  # type: ignore
        return default


# ------------------------------------------------------------------------------
# 规模与格式上限（对应代码审阅 第 6、7 项：硬限制，超限直接返回友好提示）
# ------------------------------------------------------------------------------
MAX_NODES = env_int("FTA_MAX_NODES", 500, minimum=3)
MAX_EDGES = env_int("FTA_MAX_EDGES", 2000, minimum=2)
MAX_BASIC_EVENTS = env_int("FTA_MAX_BASIC_EVENTS", 200, minimum=1)
MAX_CHILDREN_PER_GATE = env_int("FTA_MAX_CHILDREN_PER_GATE", 64, minimum=2)
MAX_ID_LEN = env_int("FTA_MAX_ID_LEN", 32, minimum=4)
MAX_NAME_LEN = env_int("FTA_MAX_NAME_LEN", 100, minimum=4)
# 坐标绝对值上限：防止超大坐标把前端画布 / 导出图撑爆
MAX_COORD = 1_000_000.0

# 合法事件 id：T（顶事件）、T0、M1/M2...、A1/G1…（中间事件）、X1/X2...（底事件）
_EVENT_ID_RE = re.compile(r"^(T\d{0,6}|[AMG]\d{1,6}|X\d{1,6})$")
# 底事件编号单独严格校验：算法会对 X 后面的部分做 int() 解析
_BASIC_EVENT_ID_RE = re.compile(r"^X\d{1,6}$")
# 节点内部 id：允许字母、数字、下划线、连字符、中文（共因图为 X22__2）
_NODE_ID_RE = re.compile(r"^[\w\-]{1,64}$", re.UNICODE)
# 名称中的控制字符（含换行）会破坏前端渲染，统一剔除
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

# 中间事件 / 顶事件的合法逻辑门
_VALID_GATES = {"AND", "OR", "与门", "或门"}
_VALID_TYPES = {"top", "middle", "basic"}


class ModelError(ValueError):
    """模型不合法时抛出，消息会直接显示在网页结果区。"""


def _dec(value: Any, field: str) -> Decimal:
    """把用户输入的概率转成 Decimal；概率必须落在 [0,1]。"""
    if isinstance(value, bool):
        raise ModelError(f"{field} 不是有效数字：{value!r}")
    try:
        d = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ModelError(f"{field} 不是有效数字：{value!r}") from exc
    if not d.is_finite():
        raise ModelError(f"{field} 不是有限数值：{value!r}")
    if d < 0 or d > 1:
        raise ModelError(f"{field} 必须在 0~1 之间：{value!r}")
    return d


def _num(value: Any, field: str) -> float:
    """把坐标等数值字段转成有限 float，非法值统一抛 ModelError。"""
    if isinstance(value, bool):
        raise ModelError(f"{field} 不是有效数字：{value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"{field} 不是有效数字：{value!r}") from exc
    if not math.isfinite(number):
        raise ModelError(f"{field} 不是有限数值：{value!r}")
    if abs(number) > MAX_COORD:
        raise ModelError(f"{field} 超出允许范围（|坐标| ≤ {MAX_COORD:g}）：{value!r}")
    return number


def _clean_name(value: Any, fallback: str) -> str:
    """清理事件名称：去控制字符、限长，空名称回退为编号。"""
    name = _CONTROL_CHARS_RE.sub("", str(value if value is not None else "")).strip()
    if not name:
        return fallback
    if len(name) > MAX_NAME_LEN:
        name = name[:MAX_NAME_LEN]
    return name


def _limit_message(what: str, limit: int) -> str:
    return (
        f"模型规模超出计算上限：{what}不能超过 {limit}，"
        "请拆分故障树或简化逻辑门后再计算。"
    )


def normalize_model(model: Dict[str, Any]) -> Dict[str, Any]:
    """
    校验并规范化前端提交的模型。

    - 规模 / 编号 / 坐标 / 名称 / 概率全部校验，非法输入抛 ModelError
    - 补齐 id、name、type、gate、probability 等默认值
    - 检查树连通性、环、孤立节点
    - 概率字符串统一为 Decimal
    """
    if not isinstance(model, dict):
        raise ModelError("模型必须是 JSON 对象")
    raw_nodes = model.get("nodes")
    raw_edges = model.get("edges")
    if raw_nodes is None:
        raw_nodes = []
    if raw_edges is None:
        raw_edges = []
    if not isinstance(raw_nodes, list):
        raise ModelError("模型的 nodes 必须是数组")
    if not isinstance(raw_edges, list):
        raise ModelError("模型的 edges 必须是数组")
    top = model.get("top")

    # ---- 规模检查（先做，避免恶意大模型进入后续 O(n²) 处理）----
    if len(raw_nodes) > MAX_NODES:
        raise ModelError(_limit_message("节点数", MAX_NODES))
    if len(raw_edges) > MAX_EDGES:
        raise ModelError(_limit_message("连线数", MAX_EDGES))

    nodes: Dict[str, Dict[str, Any]] = {}
    basic_count = 0
    for n in raw_nodes:
        if not isinstance(n, dict) or not n.get("id"):
            raise ModelError("每个节点都必须有 id")
        nid = str(n["id"]).strip()
        if not nid:
            raise ModelError("节点 id 不能为空")
        if len(nid) > MAX_ID_LEN:
            raise ModelError(f"节点 id 过长（最多 {MAX_ID_LEN} 个字符）：{nid[:MAX_ID_LEN]}…")
        if not _NODE_ID_RE.match(nid):
            raise ModelError(f"节点 id 含有非法字符：{nid!r}")
        ntype = str(n.get("type") or "middle").strip().lower()
        if ntype not in _VALID_TYPES:
            raise ModelError(f"节点 {nid} 的类型未知：{ntype}")
        name = _clean_name(n.get("name"), nid)
        node: Dict[str, Any] = {
            "id": nid,
            "name": name,
            "type": ntype,
            "x": _num(n.get("x", 0), f"节点 {nid} 的 x 坐标"),
            "y": _num(n.get("y", 0), f"节点 {nid} 的 y 坐标"),
        }
        if ntype in ("top", "middle"):
            gate = str(n.get("gate") or "OR").strip().upper()
            if gate in ("与门",):
                gate = "AND"
            if gate in ("或门",):
                gate = "OR"
            if gate not in _VALID_GATES:
                raise ModelError(f"节点 {nid} 的逻辑门必须是 AND 或 OR")
            node["gate"] = gate
            raw_event_id = str(n.get("event_id") or nid).strip()
            if raw_event_id == "":
                raw_event_id = nid
            if len(raw_event_id) > MAX_ID_LEN or not _EVENT_ID_RE.match(raw_event_id.upper()):
                raise ModelError(
                    f"节点 {nid} 的事件编号不合法：{raw_event_id!r}。"
                    "顶/中间事件编号例如 T、T0、M1、G1（字母 + 数字，不含运算符）。"
                )
            node["event_id"] = raw_event_id.upper()
        else:
            basic_count += 1
            # event_id：共因事件在多个父节点下重复引用同一个 X 编号；
            # 每个图元的内部 id 必须唯一，算法以 event_id 作为逻辑变量。
            raw_event_id = str(n.get("event_id") or nid).strip()
            if raw_event_id == "":
                raw_event_id = nid
            event_id = raw_event_id.upper()
            if not _BASIC_EVENT_ID_RE.match(event_id):
                raise ModelError(
                    f"底事件编号不合法：{raw_event_id!r}。"
                    "底事件编号必须是 X + 数字，例如 X1、X2。"
                )
            node["event_id"] = event_id
            if n.get("common_cause"):
                node["common_cause"] = True
            if n.get("id_conflict"):
                node["id_conflict"] = True
            prob_known = bool(n.get("prob_known", True))
            node["prob_known"] = prob_known
            if n.get("probability") in (None, ""):
                node["probability"] = None
            else:
                node["probability"] = float(_dec(n["probability"], f"{event_id} 概率"))
        if n.get("id_conflict"):
            node["id_conflict"] = True
        if n.get("common_cause"):
            node["common_cause"] = True
        if nid in nodes:
            raise ModelError(f"节点 id 重复：{nid}")
        nodes[nid] = node

    if basic_count > MAX_BASIC_EVENTS:
        raise ModelError(_limit_message("底事件数量", MAX_BASIC_EVENTS))

    if not top:
        # 未给顶事件时，自动把 y 最小且可带门的节点作为顶事件
        candidates = [n for n in nodes.values() if n["type"] in ("top", "middle")]
        if not candidates:
            raise ModelError("模型为空，请先添加事件")
        top = min(candidates, key=lambda n: (n["y"], n["x"]))["id"]
    top = str(top).strip()
    if top not in nodes:
        raise ModelError(f"顶事件节点不存在：{top}")
    nodes[top]["type"] = "top"
    nodes[top]["event_id"] = "T0"

    # 顶事件内部 id 尽量也固定为 T0；若 T0 已被其他节点占用，则标记冲突
    rename_map: Dict[str, str] = {}
    if top != "T0":
        if "T0" not in nodes and len("T0") <= MAX_ID_LEN:
            top_node = nodes[top]
            top_node["id"] = "T0"
            nodes["T0"] = top_node
            del nodes[top]
            rename_map[top] = "T0"
            top = "T0"
        else:
            nodes[top]["id_conflict"] = True
            nodes["T0"]["id_conflict"] = True

    # 邻接表
    children: Dict[str, List[str]] = {nid: [] for nid in nodes}
    parent: Dict[str, Optional[str]] = {nid: None for nid in nodes}
    for e in raw_edges:
        if not isinstance(e, dict):
            continue
        src, dst = str(e.get("from") or ""), str(e.get("to") or "")
        src = rename_map.get(src, src)
        dst = rename_map.get(dst, dst)
        if src not in nodes or dst not in nodes:
            continue  # 忽略指向不存在节点的旧边
        if dst in children[src]:
            continue
        children[src].append(dst)
        if parent[dst] is not None and parent[dst] != src:
            raise ModelError(f"节点 {dst} 有多个父节点，故障树要求每个子事件只有一个父事件")
        parent[dst] = src

    for gate_id, kids in children.items():
        if len(kids) > MAX_CHILDREN_PER_GATE:
            raise ModelError(
                _limit_message(f"单个门的子事件数（{gate_id}）", MAX_CHILDREN_PER_GATE)
            )

    # 连通性 + 环检测（故障树必须是一棵以顶事件为根的有向树）
    # 使用显式栈而非递归，避免深树触发 RecursionError。
    seen: set[str] = set()
    stack: List[tuple] = [(top, ())]
    while stack:
        nid, chain = stack.pop()
        if nid in chain:
            raise ModelError("模型存在环：" + " -> ".join(list(chain) + [nid]))
        if nid in seen:
            continue
        seen.add(nid)
        if nodes[nid]["type"] == "basic":
            if children[nid]:
                raise ModelError(f"底事件 {nid} 不能带有子节点")
            continue
        for child in children[nid]:
            stack.append((child, chain + (nid,)))

    if len(seen) != len(nodes):
        isolated = [nid for nid in nodes if nid not in seen]
        raise ModelError("存在未连接到顶事件的孤立节点：" + ", ".join(isolated))

    # 按最终 event_id 重新统计重复情况：
    #   底事件重复 -> 共因事件 common_cause，并共享同一个概率
    #   中间/顶事件重复 -> 编号冲突 id_conflict
    counts: Dict[str, int] = {}
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for node in nodes.values():
        key = str(node.get("event_id") or node["id"]).upper()
        counts[key] = counts.get(key, 0) + 1
        groups.setdefault(key, []).append(node)

    for key, group in groups.items():
        if len(group) <= 1:
            continue
        if group[0]["type"] != "basic":
            for node in group:
                node["id_conflict"] = True
            continue
        # 共因事件的多个图元使用同一个概率：取模型中第一个已知概率。
        chosen = next(
            (n for n in group if n.get("prob_known") and n.get("probability") is not None),
            None,
        )
        for node in group:
            node.pop("id_conflict", None)
            node["common_cause"] = True
            if chosen is not None:
                node["probability"] = chosen["probability"]
                node["prob_known"] = True

    return {
        "top": top,
        "nodes": [nodes[nid] for nid in nodes],
        "edges": [{"from": s, "to": t} for s in nodes for t in children[s]],
    }


def make_demo_model() -> Dict[str, Any]:
    """内置演示故障树：T = M1 + M2；M1 = X1*X2；M2 = X3。"""
    return normalize_model({
        "top": "T",
        "nodes": [
            {"id": "T",  "name": "顶上事件T", "type": "top",    "gate": "OR",  "x": 400, "y": 40},
            {"id": "M1", "name": "中间事件M1", "type": "middle", "gate": "AND", "x": 220, "y": 220},
            {"id": "M2", "name": "中间事件M2", "type": "middle", "gate": "AND", "x": 580, "y": 220},
            {"id": "X1", "name": "底事件X1", "type": "basic", "x": 120, "y": 400, "probability": 0.10, "prob_known": True},
            {"id": "X2", "name": "底事件X2", "type": "basic", "x": 320, "y": 400, "probability": 0.20, "prob_known": True},
            {"id": "X3", "name": "底事件X3", "type": "basic", "x": 580, "y": 400, "probability": 0.30, "prob_known": True},
            {"id": "X4", "name": "底事件X4", "type": "basic", "x": 780, "y": 400, "probability": 0.40, "prob_known": True},
        ],
        "edges": [{"from": "T", "to": "M1"}, {"from": "T", "to": "M2"},
                  {"from": "M1", "to": "X1"}, {"from": "M1", "to": "X2"},
                  {"from": "M2", "to": "X3"}, {"from": "M2", "to": "X4"}],
    })


def collect_basic_events(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """按 X 编号升序收集“唯一底事件”。

    FreeFta 中同一 X 编号可以重复出现在树的不同位置，但概率在
    “基本事件清单”中只保存一份；这里复现该语义。
    """
    m = normalize_model(model)
    uniq: Dict[str, Dict[str, Any]] = {}
    for n in m["nodes"]:
        if n["type"] == "basic":
            event_id = n.get("event_id") or n["id"]
            event_id = str(event_id).upper()
            if event_id not in uniq:
                uniq[event_id] = {"id": event_id, "name": n["name"], "probability": n["probability"],
                                  "prob_known": n["prob_known"]}
            elif n["prob_known"] and not uniq[event_id]["prob_known"]:
                uniq[event_id] = {"id": event_id, "name": n["name"], "probability": n["probability"],
                                  "prob_known": True}
    return [uniq[k] for k in sorted(uniq, key=lambda x: (len(x), x))]


def missing_basic_events(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """返回缺少概率的底事件，供弹窗使用。"""
    return [b for b in collect_basic_events(model)
            if not b.get("prob_known") or b.get("probability") in (None, "")]
