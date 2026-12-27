"""双头 1D-CNN：故障类型（4 类）+ 故障尺寸（4 类），决策 D16。

为什么是双头而不是两个模型：
    两条线共用同一段原始波形，主干学到的冲击特征对"是什么故障"和"多严重"是同一批证据；
    分成两个模型等于把同一份前向计算做两遍，还会让两个结论之间没有任何约束关系
    （比如"正常"却报出"0.028 英寸"这种自相矛盾的输出）。

尺寸头怎么处理 Normal：
    Normal 记录**没有尺寸**，硬塞一个尺寸标签就是给模型喂假标签。做法是
    尺寸损失只在故障样本上计算（`size_index == -1` 的样本被掩掉）。

推理时的类型-尺寸一致性（D16 的"屏蔽无样本类别"）：
    外圈在数据集里没有 0.028 英寸（§F1），所以外圈预测出 0.028 属于"无样本支撑的答案"。
    `mask_size_logits()` 按预测类型把不存在的尺寸类别概率置零再归一化，
    并把被屏蔽的类别名回报出来 —— 屏蔽要有记录，不能悄悄改数字。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .cnn1d import CNN1D
from bfda.labels import (  # noqa: F401  (re-export，训练侧沿用旧导入路径)
    N_SIZE,
    N_STATE,
    SIZE_CLASSES_INCH,
    SIZE_NAMES,
    STATE_NAMES,
    VALID_SIZE_BY_STATE,
    mask_report,
)

# 类别标签与屏蔽规则的**唯一来源**是 bfda.labels；
# 这里 re-export 只是为了让训练脚本的旧导入路径继续可用。
# 推理侧不要 import 本模块（顶部 import torch，会导致 Qt 与 torch 冲突，见 labels 模块说明）。


class CNN1DMultiHead(nn.Module):
    """共享主干 + 两个分类头。主干复用 `CNN1D` 的卷积栈，保证与 D13 基线可比。"""

    def __init__(self, width: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        backbone = CNN1D(n_classes=1, width=width, dropout=dropout)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        feat_dim = width * 4
        self.head_state = nn.Linear(feat_dim, N_STATE)
        self.head_size = nn.Linear(feat_dim, N_SIZE)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.pool(self.features(x)).flatten(1)
        h = self.drop(h)
        return self.head_state(h), self.head_size(h)


def mask_size_logits(size_logits: torch.Tensor, state_logits: torch.Tensor) -> torch.Tensor:
    """按**预测类型**屏蔽无样本支撑的尺寸类别，返回重新归一化后的概率。

    参数形状都是 (B, C)。返回 (B, N_SIZE) 概率，被屏蔽位置为 0。
    调用方应同时读取 `mask_report()` 里的说明，把"哪些类别因无样本被屏蔽"讲给用户。
    """

    state = state_logits.argmax(dim=-1)
    # ★ 与 `ort_backend.mask_size_probs` 同一口径：**先屏蔽 logits 再 softmax**。
    #   旧写法"先 softmax 再置零重归一"在被屏蔽类概率极高时
    #   会下溢成全 0，`argmax` 回落到 0.007 in —— 凭空给出一个尺寸。
    masked_logits = size_logits.clone()
    for i, s in enumerate(state.tolist()):
        allowed = VALID_SIZE_BY_STATE.get(int(s), ())
        keep = torch.zeros(N_SIZE, dtype=torch.bool, device=size_logits.device)
        if allowed:
            keep[list(allowed)] = True
        masked_logits[i, ~keep] = float("-inf")
    probs = torch.softmax(masked_logits, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    for i, s in enumerate(state.tolist()):
        allowed = VALID_SIZE_BY_STATE.get(int(s), ())
        if not allowed:
            probs[i, :] = 0.0
            continue
        keep = torch.zeros(N_SIZE, dtype=torch.bool, device=probs.device)
        keep[list(allowed)] = True
        probs[i, ~keep] = 0.0
        total = probs[i].sum()
        if total > 0:
            probs[i] = probs[i] / total
    return probs


def mask_report_local(state_index: int) -> str:
    """已移至 `bfda.labels.mask_report`；保留同名别名以兼容训练侧的旧调用。"""

    return mask_report(state_index)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
