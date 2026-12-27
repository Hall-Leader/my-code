"""类别标签与"类型 → 有效尺寸"的屏蔽规则。

**单独成模块的原因（重要）**：这些常量和屏蔽规则既被训练侧用，也被推理侧用，
而训练侧（`models/multitask.py`）顶部 `import torch`。推理链路上只要碰到 torch，
GUI 就会崩 —— 实测 PyQt5 先加载 Qt DLL 后再 import torch：
    OSError: [WinError 1114] DLL 初始化例程失败 → 加载 c10.dll 失败
所以把"纯数据 + 纯逻辑"抽到这里（零第三方依赖），训练侧再从本模块 re-export，
两边共用同一份定义，不会分叉。
"""

from __future__ import annotations

import operator

N_STATE = 4
N_SIZE = 4

STATE_NAMES: tuple[str, ...] = ("Normal", "IR", "OR", "Ball")
SIZE_NAMES: tuple[str, ...] = ("0.007 in", "0.014 in", "0.021 in", "0.028 in")
SIZE_CLASSES_INCH: tuple[float, ...] = (0.007, 0.014, 0.021, 0.028)


def state_of_label(label) -> str | None:                       # noqa: ANN001
    """把**任一路径**给出的类别标签归一成四分类状态名。

    ★ 为什么必须有这个函数（同一个 bug 在项目里出现过两次）：
    两条推理路径的标签口径**本来就不一样**，而代码里到处在直接比较它们：

    | 路径 | 标签口径 | 例子 |
    |---|---|---|
    | 端到端 CNN | **位置粒度**（外圈分三个位置） | `OR@6` / `OR@3` / `OR@12` |
    | 手工特征 RF | **字符串形式的索引** | `'0'` / `'1'` / `'2'` / `'3'` |

    于是 `'OR@6' != '2'`、`'Normal' != '0'` —— **两边说的其实是同一件事**，
    却被判成"两条路径结论不一致"。
    第一次踩：批量报告把 14 条记录**全标成可疑**；
    第二次踩：`_verdict()` 把一致结论标成"两路径不一致"。
    ⇒ 凡是要比较两条路径的类别，**一律先过这个函数**。
    """

    if label is None:
        return None
    # ★ 先归一输入：CSV/JSON 里的标签常带空格；整值浮点（2.0）按索引处理。
    #   原来不做 strip，`' 2 '` 会一路落到"未知标签原样返回"，
    #   于是两条路径比较时又会误报"不一致"（本函数存在的意义正是避免这种误报）。
    if isinstance(label, float):
        if not float(label).is_integer():
            return None
        label = int(label)
    if isinstance(label, str):
        label = label.strip()
        if not label:
            return None
    # 用 `operator.index` 而不是 `isinstance(x, (int, np.integer))`：
    # 本模块的设计前提是**零第三方依赖**（它是训练/推理的解耦点，见文件头），
    # 不能为了一次类型判断把 numpy 引进来。`index()` 对 Python int、numpy 整数
    # 以及其他实现了 `__index__` 的类型都成立。
    try:
        i = operator.index(label)
    except TypeError:
        pass
    else:
        return STATE_NAMES[i] if 0 <= i < len(STATE_NAMES) else None
    s = str(label)
    if s in STATE_NAMES:
        return s
    if s.lstrip("-").isdigit():                # 字符串形式的索引，如 "2"
        i = int(s)
        return STATE_NAMES[i] if 0 <= i < len(STATE_NAMES) else None
    if s == "OR" or s.startswith("OR@"):       # OR@6 / OR@3 / OR@12 → OR
        return "OR"
    if "@" in s:
        return s.split("@")[0]
    return s

# 数据集里**实际存在**的 (类型, 尺寸) 组合。外圈缺 0.028（数据集中根本没有），Normal 无尺寸。
VALID_SIZE_BY_STATE: dict[int, tuple[int, ...]] = {
    0: (),              # Normal：不输出尺寸
    1: (0, 1, 2),       # IR：0.007 / 0.014 / 0.021
    2: (0, 1, 2),       # OR：0.007 / 0.014 / 0.021（0.028 无样本）
    3: (0, 1, 2),       # Ball：0.007 / 0.014 / 0.021
}


def size_of_label(label) -> str | None:                        # noqa: ANN001
    """把**任一路径**给出的尺寸标签归一成 `SIZE_NAMES` 里的名字。

    与 `state_of_label` 是同一个道理、同一个坑：尺寸也有两套口径 ——
    端到端 CNN 与手工特征 RF 都可能给出**索引**（`0` / `"0"`），
    而真值侧是 `"0.007 in"`。直接比较必然全不相等，且**看起来像模型全错**
    （本项目实测报出 0/51，一度以为模型不可用）。
    本函数出现前，同一个坑在项目里犯了**三次**（推理层、报告层、实验脚本），
    ⇒ 凡比较尺寸类别，一律先过这里。
    """

    if label is None:
        return None
    try:
        i = operator.index(label)
    except TypeError:
        pass
    else:
        return SIZE_NAMES[i] if 0 <= i < len(SIZE_NAMES) else None
    s = str(label).strip()
    if s in SIZE_NAMES:
        return s
    if s.lstrip("-").isdigit():
        i = int(s)
        return SIZE_NAMES[i] if 0 <= i < len(SIZE_NAMES) else None
    # "0.007" / "0.007in" / "0.007 in" 都归到同一档
    try:
        v = float(s.replace("in", "").strip())
    except ValueError:
        return s
    for i, inch in enumerate(SIZE_CLASSES_INCH):
        if abs(v - inch) < 1e-6:
            return SIZE_NAMES[i]
    return s


def mask_report(state_index: int) -> str:
    """给用户看的屏蔽说明：哪些尺寸类别因为无样本被屏蔽掉了。"""

    name = STATE_NAMES[int(state_index)] if 0 <= int(state_index) < N_STATE else "?"
    if isinstance(state_index, float) and not float(state_index).is_integer():
        return f"状态索引应为整数，实得 {state_index}"
    allowed = VALID_SIZE_BY_STATE.get(int(state_index), ())
    if not allowed:
        # ★ 越界状态（4 / -1）不能套用"正常状态"的文案 —— 那是在说假话。
        if not (0 <= state_index < len(STATE_NAMES)):
            return f"未知状态({state_index})，无法判断尺寸屏蔽规则"
        return "正常状态下不输出故障尺寸"
    blocked = [SIZE_NAMES[i] for i in range(N_SIZE) if i not in allowed]
    if not blocked:
        return ""
    return f"{name} 无 {'/'.join(blocked)} 的样本，已在输出中屏蔽"


def load_label(state: str) -> str:
    """英文类别 → 中文显示名。"""

    return {"Normal": "正常", "IR": "内圈故障", "OR": "外圈故障", "Ball": "滚动体故障"}.get(state, state)
