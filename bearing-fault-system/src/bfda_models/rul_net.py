"""RUL 网络结构与常量（**模块顶层不 import torch**）。

为什么单独成文件：`train_rul.py` 顶部 import torch，而推理侧只需要 `SEQ_LEN` 与归一化口径。
一旦推理侧从 `train_rul` 导入任何东西，torch 就会被拖进 PyQt5 进程并直接崩
（`OSError: [WinError 1114] DLL 初始化例程失败 → c10.dll`）。
所以常量放在这里，`RULNet` 也定义在这里但**在函数体内部才 import torch**。
"""

from __future__ import annotations

SEQ_LEN = 64
STRIDE = 4
HIDDEN = 64
LAYERS = 2


def build_net(n_features: int, hidden: int = HIDDEN, layers: int = LAYERS, dropout: float = 0.2):
    """构造 LSTM 网络（torch 在这里才被导入）。"""

    import torch.nn as nn

    class RULNet(nn.Module):
        """两层 LSTM + 全连接头，输出归一化 RUL。"""

        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(),
                                      nn.Linear(32, 1), nn.Sigmoid())

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return RULNet()
