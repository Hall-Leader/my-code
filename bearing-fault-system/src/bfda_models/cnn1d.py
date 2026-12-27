"""1D-CNN 诊断模型（报告 §4.3 主选方案）。

输入：原始时域波形 (B, 1, L)，L=4096
结构：三层带 stride 的卷积 + BN + ReLU + MaxPool，全局平均池化后线性分类。
      用大 kernel + 大步长做前端降采样（振动信号的标准做法），参数量很小，
      CPU 上几十秒可训完。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, s: int, pool: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel_size=k, stride=s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


class CNN1D(nn.Module):
    """轻量 1D-CNN。width 控制通道基数，便于在体积/精度间调。"""

    def __init__(self, n_classes: int = 4, width: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        w = width
        self.features = nn.Sequential(
            ConvBlock(1, w, k=64, s=16, pool=2),        # 4096 -> 128 -> 64
            ConvBlock(w, w * 2, k=32, s=8, pool=2),     # 64 -> 4 -> 2
            ConvBlock(w * 2, w * 4, k=16, s=2, pool=1),  # 2 -> 1
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(w * 4, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
