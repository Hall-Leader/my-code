# -*- coding: utf-8 -*-
"""
================================================================================
【模块】FreeFta 一致性核心算法（计算代码）
--------------------------------------------------------------------------------
本模块算法逐段移植自 FreeFta V1.3 反编译源码
（FreeFta/FtaTopEvent.cs、RankCombination.cs、CutSetComparer.cs），
关键移植点均用注释标出 "与 FreeFta 对应"。

为保证与桌面版完全一致：
1. 概率使用 Python Decimal（28 位有效数字，等价 C# decimal）；
2. 最小割集沿用 FreeFta 的"布尔表达式展开 + 吸收律 + X 编号排序"；
3. 顶事件概率沿用 FreeFta 的"割集/径集较少者 + 容斥原理逐项展开"；
4. 概率重要度沿用 FreeFta 的"容斥多项式逐项形式求导"；
5. 临界重要度公式：q_i / P(T) * I_g(i)；
6. 结构重要度定性排序链逐行移植 FreeFta 的排序算法。

FreeFta 源码对照：
  https://www.jacloud.cn/freefta/pages/legacy-download.html
================================================================================
"""
from __future__ import annotations

import itertools
import re
import numpy as np
import decimal as _decimal
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN, localcontext
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from fta_model import ModelError, collect_basic_events, normalize_model

# C# decimal 中间运算可保持 28~29 位有效数字（96 位整数 + 比例因子）。
# 经与 FreeFta 原算法 C# 参考程序逐位对照：
#   1) 中间乘法精度取 29 位；
#   2) 容斥原理的逐项“加法/减法”也必须在 29 位上下文中执行。
# 因此模块导入时直接设置 Decimal 全局上下文。
DECIMAL_PRECISION = 29
_decimal.getcontext().prec = DECIMAL_PRECISION
_decimal.getcontext().rounding = ROUND_HALF_EVEN

try:  # 允许通过环境变量调整计算量上限
    from security import env_int as _env_int
except Exception:  # pragma: no cover
    def _env_int(name: str, default: int, minimum: int = 0) -> int:  # type: ignore
        return default


# ------------------------------------------------------------------------------
# 计算量硬上限（对应代码审阅 第 6 项：防止组合爆炸拖死请求线程）
# ------------------------------------------------------------------------------
# 布尔表达式展开 / 最小割集吸收时允许生成的最大候选项数
MAX_CUT_SET_TERMS = _env_int("FTA_MAX_CUT_SET_TERMS", 20000, minimum=1)
# 容斥原理允许的集合数上限（项数 = 2^n - 1，16 -> 65535 项）
MAX_COMBINATION_SETS = _env_int("FTA_MAX_COMBINATION_SETS", 16, minimum=1)
# 容斥 ± 重要度的总计算量预算（集合数 2^n × 底事件数）
MAX_COMBINATION_WORK = _env_int("FTA_MAX_COMBINATION_WORK", 500_000, minimum=1)
# 结构重要度定性排序是 O(n²)，限制参与排序的集合数
MAX_STRUCTURE_SETS = _env_int("FTA_MAX_STRUCTURE_SETS", 5000, minimum=1)


def _ensure_expansion_budget(generated: int) -> None:
    if generated > MAX_CUT_SET_TERMS:
        raise ModelError(
            f"布尔表达式展开项数超过上限（{MAX_CUT_SET_TERMS} 项）。"
            "故障树过于复杂，请拆分模型或简化逻辑门后再计算。"
        )


def _ensure_combination_budget(count: int, basics: int = 1, kind: str = "容斥原理") -> None:
    """
    容斥原理的项数是 2^count - 1，必须提前拒绝可能耗尽内存/CPU 的模型。
    """
    if count <= 0:
        return
    if count > MAX_COMBINATION_SETS:
        raise ModelError(
            f"{kind}需要展开 2^{count} 个组合项，超过上限（集合数 ≤ {MAX_COMBINATION_SETS}）。"
            "请拆分故障树或简化逻辑门后再计算。"
        )
    # 每个集合还要对每个底事件逐项求导，总工作量按 basics × 2^count 估算
    if basics * (1 << count) > MAX_COMBINATION_WORK:
        raise ModelError(
            f"{kind}计算量超过上限（约 {basics} × 2^{count} 项）。"
            "请拆分故障树或简化逻辑门后再计算。"
        )


def _event_number(token: str) -> int:
    """
    把割集里的底事件编号（X12）转成整数。
    非法编号（例如 Xfoo）统一转成 ModelError，避免冒泡成 HTTP 500。
    """
    text = str(token)
    if not text or text[0] not in ("X", "x") or not text[1:].isdigit():
        raise ModelError(f"底事件编号不合法：{token!r}（应形如 X1、X2）")
    return int(text[1:])



def _d(value: Any) -> Decimal:
    """把数值统一转成 Decimal（计算代码内部工具）。"""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _dfmt(value: Decimal) -> str:
    """去除 Decimal 尾零，显示为普通小数（FreeFta 的 ToString() 同样去尾零）。"""
    return format(value.normalize(), "f")


# ==============================================================================
# C# decimal 定点算术仿真（计算代码内部基础）
# ------------------------------------------------------------------------------
# .NET decimal 是 96 位整数 + 0~28 位 scale 的十进制定点数：
#   乘法：scale = min(28, scale_a + scale_b)，在目标 scale 处四舍六入五成双；
#   加减：scale = max(scale_a, scale_b)，数值本身可精确表示时不额外舍入；
#   除法：自然 scale 后继续补位，最多到 28 位十进制位（整数部分占用位数），
#         在目标 scale 处四舍六入五成双，再去除末尾零。
# 下面用 Python Decimal 高精度原始值 + quantize(ROUND_HALF_EVEN) 精确复现。
# ==============================================================================
def _cs_scale(x: Decimal) -> int:
    return max(0, -x.as_tuple().exponent)


def _cs_quantize(raw: Decimal, target_scale: int) -> Decimal:
    return raw.quantize(Decimal(1).scaleb(-target_scale), rounding=ROUND_HALF_EVEN)


def _cs_mul(a: Decimal, b: Decimal) -> Decimal:
    """复现 C# decimal 乘法。"""
    with localcontext() as ctx:
        ctx.prec = 100
        raw = a * b
        return _cs_quantize(raw, min(28, _cs_scale(a) + _cs_scale(b)))


def _cs_add(a: Decimal, b: Decimal) -> Decimal:
    """复现 C# decimal 加法（本程序参与运算的数值均在 decimal 范围内）。"""
    with localcontext() as ctx:
        ctx.prec = 100
        raw = a + b
        return _cs_quantize(raw, min(28, max(_cs_scale(a), _cs_scale(b))))


def _cs_sub(a: Decimal, b: Decimal) -> Decimal:
    """复现 C# decimal 减法。"""
    with localcontext() as ctx:
        ctx.prec = 100
        raw = a - b
        return _cs_quantize(raw, min(28, max(_cs_scale(a), _cs_scale(b))))


_CS_DECIMAL_MAX = Decimal("79228162514264337593543950335")  # C# decimal 96 位上限


def _cs_div(a: Decimal, b: Decimal) -> Decimal:
    """
    复现 C# decimal 除法。
    .NET 用 96 位整数表示商：从自然 scale 起不断补 10 的幂，
    直到 scale=28 或商再放大就溢出 96 位为止，然后四舍六入五成双，
    最后去掉末尾零。下面选择最大的 target_scale<=28 且
    floor(|商|*10^target_scale)<=79228162514264337593543950335，
    该规则与 VarDecDiv/Unscale 的效果一致。
    """
    with localcontext() as ctx:
        ctx.prec = 150
        raw = a / b
        target_scale = 28
        while target_scale > 0:
            scaled = (raw.copy_abs() * (Decimal(10) ** target_scale)).to_integral_value(
                rounding=ROUND_DOWN)
            if scaled <= _CS_DECIMAL_MAX:
                break
            target_scale -= 1
        result = _cs_quantize(raw, target_scale)
        # 若舍入导致刚好越过 96 位上限，按 .NET 逻辑向后退一位
        if (result.copy_abs() * (Decimal(10) ** target_scale)).to_integral_value(
                rounding=ROUND_DOWN) > _CS_DECIMAL_MAX:
            target_scale -= 1
            result = _cs_quantize(raw, target_scale)
        return result.normalize()


class _Tree:
    """树结构高速缓存：id -> 节点、父子关系、门类型。"""

    def __init__(self, model: Dict[str, Any]):
        model = normalize_model(model)
        self.top = model["top"]
        self.nodes = {n["id"]: n for n in model["nodes"]}
        self.children: Dict[str, List[str]] = {n["id"]: [] for n in model["nodes"]}
        self.parent: Dict[str, str] = {}
        for e in model["edges"]:
            self.children[e["from"]].append(e["to"])
            self.parent[e["to"]] = e["from"]
        self.basics = collect_basic_events(model)
        # 概率查找：重复出现的 X 编号共享同一概率（与 FreeFta 基本事件清单语义一致）
        self.prob_by_id = {
            b["id"].upper(): _d(b["probability"])
            for b in self.basics
            if b.get("prob_known") and b.get("probability") not in (None, "")
        }

    def gate(self, nid: str) -> str:
        return self.nodes[nid].get("gate", "OR")

    def is_basic(self, nid: str) -> bool:
        return self.nodes[nid]["type"] == "basic"

    def sorted_basic_ids(self) -> List[str]:
        """返回全部唯一底事件编号（与是否已输入概率无关）。"""
        return sorted({str(b["id"]).upper() for b in self.basics},
                      key=lambda x: (len(x), x))


# ==============================================================================
# 一、布尔表达式生成（与 FreeFta.GetBooleanExpressionString 逐段对应）
# ==============================================================================
def _boolean_expr(tree: _Tree, nid: str) -> str:
    """
    计算代码。
    FreeFta 对应：FtaTopEvent.GetBooleanExpressionString(FtaEvent)。
    约定：'+' 表示或门，'*' 表示与门，'X1' 表示底事件发生。
    """
    text = ""
    if tree.is_basic(nid):
        # 共因底事件：逻辑表达式使用 event_id（例如 X22），不使用内部图元 id X22__2
        return str(tree.nodes[nid].get("event_id") or tree.nodes[nid]["id"]).upper()

    children = tree.children[nid]
    basics = [c for c in children if tree.is_basic(c)]
    middles = [c for c in children if not tree.is_basic(c)]
    count = len(basics)
    count2 = len(middles)
    gate = tree.gate(nid)

    if gate == "AND":
        # ---- 与门：底事件先遍历，再用 '*' 连接中间事件 ----
        if basics:
            num = 0
            for basic in basics:
                if num == 0:
                    text += _boolean_expr(tree, basic) + "*"
                elif num != count - 1:
                    text += _boolean_expr(tree, basic) + "*"
                elif count2 <= 0:
                    text += _boolean_expr(tree, basic)
                else:
                    text += _boolean_expr(tree, basic) + "*"
                num += 1
        if middles:
            num2 = 0
            for middle in middles:
                text = text + "*" + _boolean_expr(tree, middle) if num2 != 0 \
                    else text + _boolean_expr(tree, middle)
                num2 += 1
    else:  # OR
        # ---- 或门：若父门为与门且子事件数>1，需加括号（复现 FreeFta 原逻辑）----
        parent = tree.parent.get(nid)
        need_paren = (tree.nodes[nid]["type"] == "middle" and parent is not None
                      and tree.gate(parent) == "AND" and len(children) > 1)
        if need_paren:
            text += "("
        if basics:
            num3 = 0
            for basic in basics:
                if num3 == 0:
                    text += _boolean_expr(tree, basic) + "+"
                elif num3 != count - 1:
                    text += _boolean_expr(tree, basic) + "+"
                elif count2 <= 0:
                    text += _boolean_expr(tree, basic)
                else:
                    text += _boolean_expr(tree, basic) + "+"
                num3 += 1
        if middles:
            num4 = 0
            for middle in middles:
                text = text + "+" + _boolean_expr(tree, middle) if num4 != 0 \
                    else text + _boolean_expr(tree, middle)
                num4 += 1
        if need_paren:
            text += ")"
    return text


def _dual_tree(tree: _Tree) -> _Tree:
    """
    计算代码。
    FreeFta 对应：FtaTopEvent.CreateSuccessTopEvent()——
    复制整棵树并把 AND/OR 全部对偶互换，原故障树的最小径集
    等于对偶树的最小割集。
    """
    model = {
        "top": tree.top,
        "nodes": [dict(n) for n in tree.nodes.values()],
        "edges": [{"from": p, "to": c}
                  for p, cs in tree.children.items() for c in cs],
    }
    for n in model["nodes"]:
        if n["type"] in ("top", "middle"):
            n["gate"] = "AND" if tree.gate(n["id"]) == "OR" else "OR"
    return _Tree(normalize_model(model))


# ==============================================================================
# 二、割集展开与最小化（与 FreeFta.GetCutSets / AddTohashSetCutSets 对应）
# ==============================================================================
def _remove_two_end_parentheses(s: str) -> str:
    """FreeFta 对应：RemoveTwoEndParentheses(string)。"""
    if len(s) > 2 and s[0] == "(":
        text = s
        if text[-1] == ")":
            flag = False
            n1 = n2 = n3 = 0
            for i, ch in enumerate(s):
                if ch == "(":
                    n2 += 1
                    if not flag:
                        n1 = i
                if ch == ")":
                    n3 += 1
                flag = n2 > n3 or (n2 == n3 and ch == ")")
            if n1 == 0:
                s = s[1:-1]
    return s


def _split_by_or(s: str) -> List[str]:
    """FreeFta 对应：SplitBooleanExpressionByOrGate(string)。"""
    s = _remove_two_end_parentheses(s)
    out: List[str] = []
    flag = False
    n = n2 = n3 = 0
    # FreeFta 原循环是 for(i=0; i<Length-1; i++)，这里保持一致
    for i in range(len(s) - 1):
        if s[i] == "(":
            n += 1
        if s[i] == ")":
            n2 += 1
        flag = n <= n2
        if s[i] == "+" and flag:
            if n3 > 0:
                out.append(s[n3 + 1:i])
            else:
                out.append(s[n3:i])
            n3 = i
    if n3 > 0:
        out.append(s[n3 + 1:])
    else:
        out.append(s[n3:])
    return out


def _split_parentheses(s: str) -> Dict[str, str]:
    """FreeFta 对应：SplitExpressionInParentheses(string)。"""
    result: Dict[str, str] = {}
    flag = False
    n1 = n2 = n3 = n4 = 0
    for i, ch in enumerate(s):
        if ch == "(":
            n2 += 1
            if not flag:
                n1 = i
        if ch == ")":
            n3 = i
            if flag and n2 - n4 == 1:
                if n1 == 0:
                    if n3 < len(s) - 1:
                        result["ContentOutFirstPairParentheses"] = s[n3 + 2:]
                        result["ContentInFirstPairParentheses"] = s[n1:n3 + 1]
                    else:
                        result["ContentOutFirstPairParentheses"] = ""
                        result["ContentInFirstPairParentheses"] = s[n1:n3 + 1]
                elif n3 < len(s) - 1:
                    result["ContentOutFirstPairParentheses"] = s[:n1 - 1] + "*" + s[n3 + 2:]
                    result["ContentInFirstPairParentheses"] = s[n1:n3 + 1]
                else:
                    result["ContentOutFirstPairParentheses"] = s[:n1 - 1]
                    result["ContentInFirstPairParentheses"] = s[n1:n3 + 1]
                if len(result) == 2:
                    return result
            n4 += 1
        flag = n2 > n4 or (n2 == n4 and ch == ")")
    return result


def order_cut_set(cut: str) -> str:
    """
    计算代码。
    FreeFta 对应：OrderCutSets(string)——把 X3*X1 归一化为 X1*X3，
    并用 SortedDictionary<int,string> 去重（键为 X 后面的编号）。
    """
    if "*" not in cut:
        return cut
    sorted_map: Dict[int, str] = {}
    last = 0
    token = ""
    for i in range(len(cut) - 1):
        if cut[i] == "*" and i > last:
            token = cut[last + 1:i] if last != 0 else cut[:i]
            key = _event_number(token)
            if key not in sorted_map:
                sorted_map[key] = token
            last = i
    token = cut[last + 1:]
    key = _event_number(token)
    if key not in sorted_map:
        sorted_map[key] = token
    return "*".join(sorted_map[k] for k in sorted(sorted_map))


def _cut_set_numeric_key(cut: str) -> Tuple[int, ...]:
    """FreeFta 对应：CutSetComparer.Compare——按 X 后编号逐位比较。"""
    return tuple(_event_number(t) for t in cut.split("*"))


def _make_hash_expander():
    """
    计算代码。
    FreeFta 对应：GetCutSets(string) + AddTohashSetCutSets(List<string>)。
    每加入一个割集：
      - 若它是已有割集的超集，丢弃；
      - 若它是已有割集的真子集，删除那些超集；
      - 重复项丢弃。
    """
    cut_sets: set[str] = set()
    budget = {"terms": 0}

    def _tick(count: int = 1) -> None:
        """统计已生成的候选项数量；超过硬上限直接抛出 ModelError。"""
        budget["terms"] += count
        _ensure_expansion_budget(budget["terms"])

    def add_all(terms_seq: List[str]) -> None:
        for item in terms_seq:
            _tick()
            if "(" in item:
                _get_cut_sets(item)
                continue
            try:
                text = order_cut_set(item)
                hs = set(text.split("*"))
                flag = True
                supersets: List[str] = []
                for existing in list(cut_sets):
                    other = set(existing.split("*"))
                    if hs.issuperset(other):
                        flag = False
                    if hs.issubset(other) and existing != text:
                        flag = True
                        supersets.append(existing)
                    if existing == text:
                        flag = False
                if flag:
                    cut_sets.add(text)
                cut_sets.difference_update(supersets)
            except ModelError:
                # 数量上限 / 编号不合法必须向上抛出，不能被吸收掉。
                raise
            except Exception:
                pass  # FreeFta 原代码同样吞掉无法解析的项

    def _get_cut_sets(expr: str) -> None:
        """FreeFta 对应：GetCutSets(string)。"""
        _tick()
        terms: List[str] = []
        num = expr.find("(")
        if num > -1:
            if num == 0:
                n1 = n2 = 0
                for i, ch in enumerate(expr):
                    if ch == "(":
                        n1 += 1
                    if ch == ")":
                        n2 += 1
                    if n1 != n2 or ch != ")":
                        continue
                    d = _split_parentheses(expr)
                    terms = _split_by_or(d["ContentInFirstPairParentheses"])
                    if len(expr) - i > 1:
                        for j in range(len(terms)):
                            terms[j] = d["ContentOutFirstPairParentheses"] + "*" + terms[j]
                        break
            else:
                d = _split_parentheses(expr)
                terms = _split_by_or(d["ContentInFirstPairParentheses"])
                for k in range(len(terms)):
                    terms[k] = d["ContentOutFirstPairParentheses"] + "*" + terms[k]
        else:
            terms.append(expr)
        add_all(terms)

    return _get_cut_sets, cut_sets


def min_cut_sets(model: Dict[str, Any]) -> List[str]:
    """
    计算代码。
    FreeFta 对应：FtaTopEvent.GetMiniCutSets()。
    """
    tree = _Tree(model)
    expr = _boolean_expr(tree, tree.top)
    expand, cut_sets = _make_hash_expander()
    for term in _split_by_or(expr):
        expand(term)
    result = sorted(cut_sets, key=_cut_set_numeric_key)
    _ensure_expansion_budget(len(result))
    return result


def min_path_sets(model: Dict[str, Any]) -> List[str]:
    """
    计算代码。
    FreeFta 对应：FtaTopEvent.GetMiniPathSets()——
    先 CreateSuccessTopEvent() 对偶化，再求对偶树的最小割集，
    最后用 List<string>.Sort()（即普通字符串排序）输出。
    """
    tree = _Tree(model)
    dual = _dual_tree(tree)
    expr = _boolean_expr(dual, dual.top)
    expand, cut_sets = _make_hash_expander()
    for term in _split_by_or(expr):
        expand(term)
    result = sorted(cut_sets)  # 与 FreeFta 一样使用默认字符串排序
    _ensure_expansion_budget(len(result))
    return result


def _expand_all_terms(expr: str) -> set:
    """
    计算代码（"全部割集"按钮）。
    把布尔表达式完全分配展开成积之和（DNF），不执行吸收律，
    得到所有割集（含可被吸收的非最小割集）。
    """
    def split_top(s: str, sep: str) -> List[str]:
        s = _remove_two_end_parentheses(s)
        parts: List[str] = []
        depth = 0
        start = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == sep and depth == 0:
                parts.append(s[start:i])
                start = i + 1
        parts.append(s[start:])
        return [p for p in parts if p != ""]

    def expand_and(term: str) -> List[List[str]]:
        factors = split_top(term, "*")
        expanded: List[List[str]] = [[]]
        for fac in factors:
            fac = fac.strip()
            if fac.startswith("(") and fac.endswith(")"):
                inner = fac[1:-1]
                choices: List[List[str]] = []
                for alt in split_top(inner, "+"):
                    expanded_alt = expand_and(alt) if "*" in alt else [expand_or_atom(alt)]
                    for base in expanded:
                        for atom_seq in expanded_alt:
                            choices.append(base + atom_seq)
                            _ensure_expansion_budget(len(choices))
                expanded = choices
            else:
                expanded = [base + [fac] for base in expanded]
                _ensure_expansion_budget(len(expanded))
        return expanded

    def expand_or_atom(atom: str) -> List[str]:
        if "*" in atom:
            return expand_and(atom)[0]
        return [atom]

    def expand_or(expr_or: str) -> List[List[str]]:
        out: List[List[str]] = []
        for term in split_top(expr_or, "+"):
            out.extend(expand_and(term))
        return out

    terms = expand_or(expr)
    result = set()
    for atoms in terms:
        text = "*".join(atoms)
        try:
            result.add(order_cut_set(text))
        except Exception:
            pass
    return result


def all_cut_sets(model: Dict[str, Any]) -> List[str]:
    """计算代码。布尔表达式完全展开后的全部割集（未吸收）。"""
    tree = _Tree(model)
    expr = _boolean_expr(tree, tree.top)
    result = sorted(_expand_all_terms(expr), key=_cut_set_numeric_key)
    _ensure_expansion_budget(len(result))
    return result


# ==============================================================================
# 三、组合枚举（与 FreeFta.RankCombination.combine 完全一致，顺序也一致）
# ==============================================================================
def rank_combinations(a: Sequence[int], m: int) -> List[List[int]]:
    """
    计算代码。
    FreeFta 对应：RankCombination.combine(int[] a, int m)。
    注意：这里不仅复现组合本身，还复现组合的【生成顺序】，
    因为容斥原理逐项相加时，Decimal 的舍入顺序会影响末位。
    """
    length = len(a)
    if m > length:
        raise ValueError(f"组合数错误：数组只有 {length} 个元素，不能取 {m} 个")
    out: List[List[int]] = []
    bs = [0] * length
    for i in range(m):
        bs[i] = 1
    flag2 = False
    num = 0
    num2 = 0

    def pick() -> List[int]:
        return [a[i] for i in range(length) if bs[i] == 1]

    while True:
        out.append(pick())
        for k in range(length - 1):
            if bs[k] == 1 and bs[k + 1] == 0:
                bs[k] = 0
                bs[k + 1] = 1
                num = k
                break
        num2 = 0
        for l in range(num):
            if bs[l] == 1:
                num2 += 1
        for n in range(num):
            bs[n] = 1 if n < num2 else 0
        flag2 = True
        for idx in range(length - m, length):
            if bs[idx] == 0:
                flag2 = False
                break
        if flag2:
            break
    if length != m:
        out.append(pick())
    return out


# ==============================================================================
# 四、顶事件概率（与 FreeFta.GetTopEventProbility* 对应）
# ==============================================================================
def _calc_prob_by_cut_sets(tree: _Tree, ordered: str) -> Decimal:
    """
    FreeFta 对应：CalculateProbilityByCutSets(string)。
    内部乘法全部使用 _cs_mul 复现 C# decimal 定点乘法。
    """
    result = Decimal("1.0")  # C# 源码为 decimal result = 1.0m
    if ordered == "0":
        return Decimal("0.0")
    if ordered == "1":
        return Decimal("1.0")
    if "*" in ordered:
        last = 0
        token = ""
        for i in range(len(ordered) - 1):
            if ordered[i] == "*" and i > last:
                token = ordered[last + 1:i] if last != 0 else ordered[:i]
                result = _cs_mul(result, tree.prob_by_id[token])
                last = i
        token = ordered[last + 1:]
        result = _cs_mul(result, tree.prob_by_id[token])
    else:
        result = _cs_mul(result, tree.prob_by_id[ordered])
    return result


def _calc_prob_by_path_sets(tree: _Tree, ordered: str) -> Decimal:
    """
    FreeFta 对应：CalculateProbilityByPathSets(string)。
    每个径集概率为 (1-q) 的连乘。
    """
    result = Decimal("1.0")  # C# 源码为 decimal result = 1.0m
    if "*" in ordered:
        last = 0
        token = ""
        for i in range(len(ordered) - 1):
            if ordered[i] == "*" and i > last:
                token = ordered[last + 1:i] if last != 0 else ordered[:i]
                result = _cs_mul(result, _cs_sub(Decimal(1), tree.prob_by_id[token]))
                last = i
        token = ordered[last + 1:]
        result = _cs_mul(result, _cs_sub(Decimal(1), tree.prob_by_id[token]))
        return result
    return _cs_mul(result, _cs_sub(Decimal(1), tree.prob_by_id[ordered]))


def top_probability_by_cut_sets(model: Dict[str, Any], cuts: List[str]) -> Decimal:
    """
    计算代码。
    FreeFta 对应：GetTopEventProbilityByMiniCutSets(List<string>)。
    P(T) = ΣP(C_i) - ΣP(C_i*C_j) + ΣP(C_i*C_j*C_k) - ...
    累加/累减使用 _cs_add/_cs_sub，复现 C# decimal 的 scale 对齐规则。
    """
    tree = _Tree(model)
    _ensure_combination_budget(len(cuts), kind="顶事件概率容斥")
    result = Decimal("0.0")  # C# 源码为 decimal result = 0.0m
    for c in cuts:
        result = _cs_add(result, _calc_prob_by_cut_sets(tree, c))
    n = len(cuts)
    if n >= 2:
        arr = list(range(n))
        for j in range(2, n + 1):
            for item in rank_combinations(arr, j):
                text = "*".join(cuts[item[k]] for k in range(len(item)))
                term = _calc_prob_by_cut_sets(tree, order_cut_set(text))
                if (j - 1) % 2 == 1:
                    result = _cs_sub(result, term)
                else:
                    result = _cs_add(result, term)
    return result


def top_probability_by_path_sets(model: Dict[str, Any], paths: List[str]) -> Decimal:
    """
    计算代码。
    FreeFta 对应：GetTopEventProbilityByMiniPathSets(List<string>)。
    P(T) = 1 - ΣP'(P_i) + ΣP'(P_i*P_j) - ...，其中 P'=1-q。
    """
    tree = _Tree(model)
    _ensure_combination_budget(len(paths), kind="顶事件概率容斥")
    result = Decimal("1.0")  # C# 源码为 decimal result = 1.0m
    for p in paths:
        result = _cs_sub(result, _calc_prob_by_path_sets(tree, p))
    n = len(paths)
    if n >= 2:
        arr = list(range(n))
        for j in range(2, n + 1):
            for item in rank_combinations(arr, j):
                text = "*".join(paths[item[k]] for k in range(len(item)))
                term = _calc_prob_by_path_sets(tree, order_cut_set(text))
                if j % 2 == 1:
                    result = _cs_sub(result, term)
                else:
                    result = _cs_add(result, term)
    return result


def top_event_probability(model: Dict[str, Any]) -> Decimal:
    """FreeFta 对应：GetTopEventProbility()——割集/径集哪个少用哪个。"""
    cuts = min_cut_sets(model)
    paths = min_path_sets(model)
    if len(cuts) <= len(paths):
        return top_probability_by_cut_sets(model, cuts)
    return top_probability_by_path_sets(model, paths)


# ==============================================================================
# 五、概率重要度（与 FreeFta.CalculateProbilityImportanceDegree* 对应）
# ==============================================================================
def _differentiate(cut: str, event_id: str) -> str:
    """
    计算代码。
    FreeFta 对应：DifferentiateString(string,string)。
    对割集乘积项 X_a*X_b 关于 X_i 形式求导：
      含 X_i -> 去掉 X_i；不含 -> "0"；单项 -> "1"。
    """
    events = cut.split("*") if "*" in cut else [cut]
    if event_id in events:
        if len(events) == 1:
            return "1"
        events.remove(event_id)
        return "*".join(events)
    return "0"


def _calc_prob_for_importance_by_path_sets(tree: _Tree, ordered: str) -> Decimal:
    """
    FreeFta 对应：CalculateProbilityForImportanceDegreeByPathSets(string)。
    注意该函数对普通径集概率取相反数（与源码一致）。
    """
    result = Decimal("1.0")
    if ordered == "0":
        return Decimal("0.0")
    if ordered == "1":
        # C# 源码：num=1.0m 后统一 return -num，因此返回 -1
        return Decimal("-1.0")
    if "*" in ordered:
        last = 0
        token = ""
        for i in range(len(ordered) - 1):
            if ordered[i] == "*" and i > last:
                token = ordered[last + 1:i] if last != 0 else ordered[:i]
                result = _cs_mul(result, _cs_sub(Decimal(1), tree.prob_by_id[token]))
                last = i
        token = ordered[last + 1:]
        result = _cs_mul(result, _cs_sub(Decimal(1), tree.prob_by_id[token]))
        return -result
    return -_cs_mul(result, _cs_sub(Decimal(1), tree.prob_by_id[ordered]))


def _importance_by_cut_sets(tree: _Tree, cuts: List[str]) -> Dict[str, Decimal]:
    """FreeFta 对应：CalculateProbilityImportanceDegreeByMiniCutSets。"""
    result: Dict[str, Decimal] = {}
    n = len(cuts)
    _ensure_combination_budget(n, basics=len(tree.sorted_basic_ids()), kind="概率重要度")
    for basic in tree.sorted_basic_ids():
        total = Decimal("0.0")
        for c in cuts:
            total = _cs_add(total, _calc_prob_by_cut_sets(tree, _differentiate(c, basic)))
        if n >= 2:
            arr = list(range(n))
            for j in range(2, n + 1):
                for item in rank_combinations(arr, j):
                    text = "*".join(cuts[item[k]] for k in range(len(item)))
                    term = _calc_prob_by_cut_sets(
                        tree, _differentiate(order_cut_set(text), basic))
                    if (j - 1) % 2 == 1:
                        total = _cs_sub(total, term)
                    else:
                        total = _cs_add(total, term)
        result[basic] = total
    return result


def _importance_by_path_sets(tree: _Tree, paths: List[str]) -> Dict[str, Decimal]:
    """FreeFta 对应：CalculateProbilityImportanceDegreeByMiniPathSets。"""
    result: Dict[str, Decimal] = {}
    n = len(paths)
    _ensure_combination_budget(n, basics=len(tree.sorted_basic_ids()), kind="概率重要度")
    for basic in tree.sorted_basic_ids():
        total = Decimal("0.0")
        for p in paths:
            total = _cs_sub(total, _calc_prob_for_importance_by_path_sets(
                tree, _differentiate(p, basic)))
        if n >= 2:
            arr = list(range(n))
            for j in range(2, n + 1):
                for item in rank_combinations(arr, j):
                    text = "*".join(paths[item[k]] for k in range(len(item)))
                    term = _calc_prob_for_importance_by_path_sets(
                        tree, _differentiate(order_cut_set(text), basic))
                    if j % 2 == 1:
                        total = _cs_sub(total, term)
                    else:
                        total = _cs_add(total, term)
        result[basic] = total
    return result


def probability_importance(model: Dict[str, Any]) -> Dict[str, Decimal]:
    """FreeFta 对应：CalculateProbilityImportanceDegree()。"""
    tree = _Tree(model)
    cuts = min_cut_sets(model)
    paths = min_path_sets(model)
    if len(cuts) <= len(paths):
        return _importance_by_cut_sets(tree, cuts)
    return _importance_by_path_sets(tree, paths)


# ==============================================================================
# 六、临界（关键）重要度（与 FreeFta.CalculateCriticalImportanceDegree 对应）
# ==============================================================================
def critical_importance(model: Dict[str, Any]) -> Dict[str, Decimal]:
    """
    计算代码。
    FreeFta 对应：CalculateCriticalImportanceDegree()。
    I_c(i) = q_i / P(T) * I_g(i)。
    """
    tree = _Tree(model)
    cuts = min_cut_sets(model)
    paths = min_path_sets(model)
    if len(cuts) <= len(paths):
        top_p = top_probability_by_cut_sets(model, cuts)
        ig = _importance_by_cut_sets(tree, cuts)
    else:
        top_p = top_probability_by_path_sets(model, paths)
        ig = _importance_by_path_sets(tree, paths)
    out: Dict[str, Decimal] = {}
    if top_p > 0:
        for basic in tree.sorted_basic_ids():
            q = tree.prob_by_id[basic]
            # 严格按 FreeFta 的 C# 运算顺序：q / P(T) * I_g(i)，
            # 除法和乘法均用 C# decimal 定点规则复现。
            out[basic] = _cs_mul(_cs_div(q, top_p), ig[basic])
    else:
        for basic in tree.sorted_basic_ids():
            out[basic] = Decimal(0)
    return out


# ==============================================================================
# 七、结构重要度（与 FreeFta.CalculateStructureImportanceDegree 逐行对应）
# ==============================================================================
def structure_importance_chain(model: Dict[str, Any]) -> str:
    """
    计算代码。
    FreeFta 对应：FtaTopEvent.CalculateStructureImportanceDegree()。
    FreeFta 输出的是定性排序链，例如 I(X1)>I(X3)=I(X2)。
    本函数逐行移植其排序算法（含与源码一致的冒泡规则与相等关系表）。
    """
    cuts = min_cut_sets(model)
    paths = min_path_sets(model)
    selected = cuts if len(cuts) <= len(paths) else paths
    if len(selected) > MAX_STRUCTURE_SETS:
        raise ModelError(
            f"结构重要度排序需要处理 {len(selected)} 个集合，超过上限（{MAX_STRUCTURE_SETS}）。"
            "请拆分故障树或简化逻辑门后再计算。"
        )

    text = "*".join(selected)
    text = order_cut_set(text)
    event_list = text.split("*")

    # 每个事件 -> 包含该事件的割集（或径集）数组集合
    dictionary: Dict[str, List[List[str]]] = {}
    for event in event_list:
        arrays: List[List[str]] = []
        for item in selected:
            # 注意：FreeFta 使用 Regex.IsMatch（全串搜索），Python 必须用 re.search
            if (re.search(r"^" + re.escape(event) + r"$", item)
                    or re.search(r"^" + re.escape(event) + r"\*", item)
                    or re.search(r"\*" + re.escape(event) + r"\*", item)
                    or re.search(r"\*" + re.escape(event) + r"$", item)):
                arrays.append(item.split("*"))
        dictionary[event] = arrays

    equal_table: Dict[str, str] = {}
    for i in range(1, len(event_list)):
        for j in range(len(event_list) - i):
            flag = False
            flag2 = False
            for k in range(len(dictionary[event_list[j]])):
                if len(dictionary[event_list[j]][k]) == 1:
                    flag = True
            for l in range(len(dictionary[event_list[j + 1]])):
                if len(dictionary[event_list[j + 1]][l]) == 1:
                    flag2 = True
            if flag and not flag2:
                event_list[j], event_list[j + 1] = event_list[j + 1], event_list[j]
                continue
            if flag and flag2:
                if event_list[j] not in equal_table:
                    equal_table[event_list[j]] = event_list[j + 1]
                continue

            flag3 = True
            if (len(dictionary[event_list[j]]) == 1
                    and len(dictionary[event_list[j]]) == len(dictionary[event_list[j + 1]])
                    and len(dictionary[event_list[j]][0]) == len(dictionary[event_list[j + 1]][0])):
                for m in range(len(dictionary[event_list[j]][0])):
                    if dictionary[event_list[j]][0][m] != dictionary[event_list[j + 1]][0][m]:
                        flag3 = False
            if (len(dictionary[event_list[j]]) == 1
                    and len(dictionary[event_list[j]]) == len(dictionary[event_list[j + 1]])
                    and len(dictionary[event_list[j]][0]) == len(dictionary[event_list[j + 1]][0])
                    and flag3):
                if event_list[j] not in equal_table:
                    equal_table[event_list[j]] = event_list[j + 1]
                continue

            flag4 = True
            num = 0
            for n in range(len(dictionary[event_list[j]])):
                if n == 0:
                    num = len(dictionary[event_list[j]][0])
                elif num != len(dictionary[event_list[j]][n]):
                    flag4 = False
                    break
            for n2 in range(len(dictionary[event_list[j + 1]])):
                if num != len(dictionary[event_list[j + 1]][n2]):
                    flag4 = False
                    break
            if flag4:
                if len(dictionary[event_list[j]]) > len(dictionary[event_list[j + 1]]):
                    event_list[j], event_list[j + 1] = event_list[j + 1], event_list[j]
                if (len(dictionary[event_list[j]]) == len(dictionary[event_list[j + 1]])
                        and event_list[j] not in equal_table):
                    equal_table[event_list[j]] = event_list[j + 1]
                continue

            num3 = 0
            num4 = 0
            for n5 in range(len(dictionary[event_list[j]])):
                if n5 == 0:
                    num3 = len(dictionary[event_list[j]][0])
                elif len(dictionary[event_list[j]][n5]) < num3:
                    num3 = len(dictionary[event_list[j]][n5])
            for n6 in range(len(dictionary[event_list[j + 1]])):
                if n6 == 0:
                    num4 = len(dictionary[event_list[j + 1]][0])
                elif len(dictionary[event_list[j + 1]][n6]) < num4:
                    num4 = len(dictionary[event_list[j + 1]][n6])
            if (len(dictionary[event_list[j]]) == len(dictionary[event_list[j + 1]])
                    and num3 < num4):
                event_list[j], event_list[j + 1] = event_list[j + 1], event_list[j]
                continue

            num7 = 0.0
            num8 = 0.0
            for n9 in range(len(dictionary[event_list[j]])):
                num7 += 1.0 / (2.0 ** (len(dictionary[event_list[j]][n9]) - 1))
            for n10 in range(len(dictionary[event_list[j + 1]])):
                num8 += 1.0 / (2.0 ** (len(dictionary[event_list[j + 1]][n10]) - 1))
            if num7 > num8:
                event_list[j], event_list[j + 1] = event_list[j + 1], event_list[j]
            if num7 == num8 and event_list[j] not in equal_table:
                equal_table[event_list[j]] = event_list[j + 1]

    out = ""
    for idx in range(len(event_list) - 1, -1, -1):
        if idx != 0:
            left_eq = equal_table.get(event_list[idx]) == event_list[idx - 1]
            right_eq = equal_table.get(event_list[idx - 1]) == event_list[idx]
            out += f"I({event_list[idx]})>" if (not left_eq and not right_eq) \
                else f"I({event_list[idx]})="
        else:
            out += f"I({event_list[idx]})"
    return out


def numeric_structure_importance(model: Dict[str, Any]) -> Dict[str, str]:
    """
    计算代码（补充输出，向量化优化版）。

    结构重要度数值定义：
        I_phi(i) = 使 i 成为关键事件（翻转后顶事件输出改变）的其余变量组合数 / 2^(n-1)

    当底事件数 n<=22 时，用 NumPy 一次性生成 2^n 个状态并向量化求值，
    避免纯 Python 双重循环导致页面卡死；n>22 时返回空字典，
    由网页只展示 FreeFta 定性比较链并提示数值部分已省略。
    """
    tree = _Tree(model)
    basics = tree.sorted_basic_ids()
    n = len(basics)
    if n == 0:
        return {}
    if n > 22:
        return {}

    size = 1 << n
    exps = np.arange(n - 1, -1, -1, dtype=np.uint32)
    idx = np.arange(size, dtype=np.uint32)
    # state: shape (2^n, n)，第 i 列对应第 i 个底事件的 0/1 状态
    state = ((idx[:, None] >> exps[None, :]) & 1).astype(np.uint8)
    col = {b: i for i, b in enumerate(basics)}

    def eval_node(nid: str):
        if tree.is_basic(nid):
            event_id = str(tree.nodes[nid].get("event_id") or nid).upper()
            return state[:, col[event_id]]
        vals = [eval_node(c) for c in tree.children[nid]]
        if not vals:
            return np.zeros(size, dtype=np.uint8)
        if tree.gate(nid) == "AND":
            return np.all(vals, axis=0).astype(np.uint8)
        return np.any(vals, axis=0).astype(np.uint8)

    base = eval_node(tree.top)
    counts = {b: 0 for b in basics}
    for i, b in enumerate(basics):
        state[:, i] ^= 1
        flipped = eval_node(tree.top)
        # 这里对全部 2^n 个状态计数，每个临界组合（x_i=0 与 x_i=1）各出现一次，
        # 而定义只统计固定 x_i=0 的一侧，故计数除以 2 再配 2^(n-1) 分母。
        counts[b] = int(np.count_nonzero(flipped != base)) // 2
        state[:, i] ^= 1

    denom = 2 ** (n - 1)
    out: Dict[str, str] = {}
    for b in basics:
        out[b] = f"{counts[b]}/{denom} = {Decimal(counts[b]) / Decimal(denom)}"
    return out


# ==============================================================================
# 八、真值表（计算代码 / 输出代码）
# ==============================================================================
def truth_table(model: Dict[str, Any], max_rows: int = 4096) -> Dict[str, Any]:
    """
    计算代码。
    枚举所有底事件 0/1 组合，按二进制从 0..2^n-1 排列，
    每行输出 X1..Xn 与顶事件输出（1=发生）。
    """
    tree = _Tree(model)
    basics = tree.sorted_basic_ids()
    n = len(basics)

    def top_value(state: Dict[str, int], nid: str) -> int:
        if tree.is_basic(nid):
            event_id = str(tree.nodes[nid].get("event_id") or nid).upper()
            return state[event_id]
        vals = [top_value(state, c) for c in tree.children[nid]]
        if tree.gate(nid) == "AND":
            return 1 if all(v == 1 for v in vals) else 0
        return 1 if any(v == 1 for v in vals) else 0

    rows: List[List[int]] = []
    truncated = False
    for num in range(2 ** n):
        if len(rows) >= max_rows:
            truncated = True
            break
        bits = [(num >> (n - 1 - i)) & 1 for i in range(n)]
        state = {basics[i]: bits[i] for i in range(n)}
        rows.append(bits + [top_value(state, tree.top)])
    return {"events": basics, "rows": rows, "truncated": truncated}


# ==============================================================================
# 九、完整性检查（与 FreeFta.CheckFtaStructure 对应）
# ==============================================================================
def check_structure(model: Dict[str, Any]) -> str:
    """
    校验代码。
    FreeFta 对应：FtaTopEvent.CheckFtaStructure()——
    任一非底事件的子事件少于 2 个都视为结构不完整。
    """
    tree = _Tree(model)
    problems: List[str] = []

    def walk(nid: str) -> None:
        if tree.is_basic(nid):
            return
        children = tree.children[nid]
        if len(children) < 2:
            problems.append(f"{nid}:{tree.nodes[nid]['name']}")
        for c in children:
            walk(c)

    walk(tree.top)
    return "；".join(problems)


def check_probabilities(model: Dict[str, Any]) -> List[str]:
    """校验代码：返回缺少概率的底事件编号（用于弹窗）。"""
    return [b["id"] for b in collect_basic_events(model)
            if not b.get("prob_known") or b.get("probability") in (None, "")]
