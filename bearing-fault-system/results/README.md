# 实验结果输出（2026-12-26）

本目录收录用于论文修订稿的汇总实验结果，均为脚本输出，未作手工修改。

- `cv_verification.json`：三折按记录分组验证的逐折指标、均值与总体标准差、配对 t 检验与符号检验。
- `cwru_ablation.json`：训练量消融（42 → 28 条记录）与测试记录替换的三组轮转结果。
- `independent_calibration.json`：训练池样本外校准参数、固定测试集 ECE/NLL、三种融合规则与 McNemar 检验。
- `rul_lobo.json`：11 个测试轴承的留一轴承共形区间校准，逐轴承覆盖率与平均宽度。

复现说明见 [`../docs/reproducibility.md`](../docs/reproducibility.md)；数据划分与样本数见论文 1.1 节。
