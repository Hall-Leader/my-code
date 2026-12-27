"""模型子包：网络结构、训练/导出脚本，以及应用运行时会用到的特征与健康指标。

为什么单独成包（原来放在 `src/bfda/models/`）:
    模型侧的改动（网络结构、特征口径、训练与导出）节奏和应用界面代码完全不同，
    混在一个包里时，读代码要在一堆 GUI 文件里翻模型；改成同级包后，
    模型部分可以单独阅读、单独跑命令，也可以单独在 IDE 里打开本目录。

依赖方向（单向，便于保持边界清楚）:
    bfda_models  →  bfda.config / bfda.data / bfda.labels / bfda.signal
    应用 bfda    →  bfda_models（`bfda.features` 的基线特征、
                    `bfda.rul_predictor` 的健康指标与序列特征）

常用入口（在项目根目录执行，需 `PYTHONPATH=src`）:
    .venv\\Scripts\\python.exe -m bfda_models.train_multitask --epochs 60 --cv
    .venv\\Scripts\\python.exe -m bfda_models.train_handcrafted --augment48k
    .venv\\Scripts\\python.exe -m bfda_models.export_onnx_multitask
    .venv\\Scripts\\python.exe -m bfda_models.train_rul --epochs 120

⚠️ 本文件**不要** import torch / sklearn 等重依赖：
    应用启动只需要 `health` / `rul_features` / `rul_net` 这几个轻量模块，
    在包顶层导入 torch 会让每次打开界面都白白多等几秒。
"""
