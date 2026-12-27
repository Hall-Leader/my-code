# 复现说明（交付物 ⑦）

本文件回答一个问题：**报告/软件里的每一个数字，是用哪条命令、在哪份数据上算出来的？**
所有命令在本机（Python 3.14.3 / Windows 11）实测跑通过。

> 原则：任何"我调过参"的地方都写出命令与结果文件路径。
> 你按本文从上到下执行一遍，应当得到与本项目报告一致的数字。

---

## 0. 环境准备（一次性）

### 0.1 三个已知环境坑（本机实测，绕法已验证）

| 坑 | 现象 | 绕法 |
|---|---|---|
| PyPI 直连不通 | `pip install` 假死十几分钟无输出 | 所有 pip 命令显式加 `--index-url https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com` |
| `tempfile.mkdtemp()` 建出不可写目录 | `os.mkdir(p, 0o700)` 后写入报 `PermissionError [Errno 13]`，而 `os.mkdir(p)` 正常。pip / venv 的 ensurepip / PyInstaller 都死在这一行 | 把 `pylib/` 放进 `PYTHONPATH`（内含 `sitecustomize.py`，重写 `mkdtemp` 不传 `0o700`） |
| venv 创建不能用默认流程 | `python -m venv` 会调 ensurepip 而死在上一行 | 用 `python -m venv --system-site-packages --without-pip .venv` + `uv pip install` |
| （另有两条与打包/并行有关，见第 5 节） | | |

### 0.2 建开发环境（跑训练与评估用）

```bat
cd /d "D:\deepseek haness work\bearing-fault-system"
set PYTHONPATH=%CD%\pylib;%CD%\src
python -m venv --system-site-packages --without-pip .venv
uv pip install --python .venv\Scripts\python.exe --no-cache numpy scipy scikit-learn onnx onnxruntime matplotlib python-docx PyQt5
```

本机实测：`uv` 装齐上述依赖 **29 秒**；同样的包换成 pip 走同一镜像，一小时仍未拉齐
（pip 会在索引上反复试探且长时间静默）。**能用 uv 就用 uv。**

### 0.3 数据落地

| 数据 | 位置 | 来源 |
|---|---|---|
| CWRU 全量 | `C:\Users\SAD\Downloads\CRWU凯斯西储大学轴承数据\CRWU\` | 已在本机；161 个 `.mat`，全部 MATLAB v5 格式 |
| PRONOSTIA / FEMTO | `data/raw/pronostia/`（约 3.5 GB） | `scripts/download-femto.mjs` 从 `phm-datasets.s3.amazonaws.com` 下载，再 `scripts/extract-femto.py` 解三层嵌套 zip |

---

## 1. 数据集划分（三维分层，决策 D15）

```bat
set PYTHONPATH=src
.venv\Scripts\python.exe -m bfda.data.inventory        :: 体检：单元完整性、载荷唯一性、Batch-B 隔离
.venv\Scripts\python.exe -m bfda.data.build_manifest   :: 产出清单与划分说明
.venv\Scripts\python.exe -m bfda.data.windows          :: 切窗自检（账目必须对上）
```

**应当得到**：

- 全量 64 条记录 = 主集 56 + Batch-B 8
- 主集 56 条 / **1922 窗口**；train 42 条 / **1426 窗**，test 14 条 / **496 窗**
- 测试集载荷分布 **0/1/2/3 HP = 4/4/3/3**，16 个 (类型,尺寸) 单元全覆盖
- 训练集归一化统计量 `mean=0.007256 std=0.353759`（**只取自训练集**）

产物：`data/processed/dataset_manifest.json`、[dataset_plan.md](../reports/dataset_plan.md)、
`reports/full_cwru_inventory.csv`

> 关于 `Batch-B`：12k 目录下的 8 个 0.028 英寸文件，实测谱上限被 6 kHz 截止（⇒ 确为 12 kHz 采样），
> 但 RMS 0.84~2.08 g、峭度 0.4~0.87，与同子集记录分布不同，判定为另一批次，剔除。
> 依据见决策记录 §F2。

---

## 2. 诊断模型（双头 CNN + 手工特征 RF）

### 2.1 训练与交叉验证

```bat
.venv\Scripts\python.exe -m bfda_models.train_multitask --epochs 60 --cv
.venv\Scripts\python.exe -m bfda_models.train_handcrafted
.venv\Scripts\python.exe -m bfda_models.train_baselines          :: SVM / 随机森林基线（报告 §4.2）
```

**应当得到**（`reports/diagnosis_multitask.json`、`reports/diagnosis_handcrafted.json`）：

| 指标 | 数值 |
|---|---|
| 测试集（14 条 / 496 窗）类型准确率 | **1.0000**，宏 F1 1.0000 |
| 测试集尺寸准确率 | CNN 0.9709；手工特征 RF **1.0000** |
| 换载荷轮转 CV 类型准确率 | CNN 0.9853；RF **0.9874** |
| 换载荷轮转 CV 尺寸准确率 | CNN 0.8738；RF **0.9770** |

### 2.2 方法对照（本项目最重要的发现之一）

```bat
.venv\Scripts\python.exe -m bfda_models.analyze_rf_shortcut
.venv\Scripts\python.exe -m bfda_models.train_ensemble
```

结论（`reports/method_comparison.json`、`reports/ensemble_comparison.json`）：
**手工特征在"故障严重度"这一维明显优于端到端 CNN**（0.9770 vs 0.8738），
与报告 §4.3 的预期相反；集成并未胜过 RF。
另有特征消融：仅用频域 7 维即可达类型准确率 0.9960 —— 这说明
决策记录 §C2 那条"包络谱不可靠"**只适用于单一谱峰阈值判据**，不适用于多特征学习模型。

### 2.3 导出 ONNX 并验证数值一致（上线前必查）

```bat
.venv\Scripts\python.exe -m bfda_models.export_onnx_multitask
.venv\Scripts\python.exe -m bfda.ort_backend
```

**判据**：`reports/onnx_export_consistency.json` 里
`state_class_agreement` 与 `size_class_agreement` 均为 `true`，`max_abs_diff < 1e-4`。
本机实测：诊断在 496 个真实测试窗上类别逐样本一致；RUL 最大绝对差 **1.58e-06**。

### 2.4 概率校准（让置信度更诚实）

```bat
.venv\Scripts\python.exe -m bfda_models.calibrate_diagnosis
```

**产物**：`models/diagnosis_calibration.json`（推理时读取）、
`reports/diagnosis_calibration.json`（可靠性表与留出折细节）。

**实测**（14 条测试记录 / 496 窗，模型训练时未见过这些记录）：

| 指标 | 校准前 | 校准后 |
|---|---|---|
| CNN 窗口级 ECE | 0.0046 | **0.0025**（T = 0.4536） |
| RF 窗口级 ECE | 0.0604 | **0.0013**（T = 0.2000） |
| CNN 文件级 ECE（界面展示那一层） | 0.0072 | **0.0039** |
| RF 文件级 ECE | 0.0733 | **0.0015** |

说明：

- 温度缩放**不改变 argmax**，所以分类准确率（0.998）不受影响，只改"把握程度"的表述；
- 按记录 2 折留出做的 ECE 估计方向一致（见 `reports/diagnosis_calibration.json` 的 `holdout`）；
- T 被限制在 `[0.2, 5]`，避免在 496 个窗口上拟合出饱和概率（显示 100% 比不校准更糟）；
- RF 温度落在下界，说明它的原始概率**欠自信**（400 棵树在窗口级平均后整体偏软），
  这是真实特性、不是 bug。

> 为什么必须走 ONNX：**Qt 与 torch 无法共存于同一进程**
> （PyQt5 构造后再 `import torch` 报 `WinError 1114` 加载 `c10.dll` 失败）。
> 见决策记录 §J1。

---

## 3. 寿命预测（RUL）

### 3.1 真值（与官方 11 个值对齐）

```bat
.venv\Scripts\python.exe scripts\build_rul_truth.py
```

`Full_Test_Set` 里 11 个测试轴承是跑到失效的完整轨迹，从其采样段数推出失效时刻
（每段 10 秒）。**本机推导值与 PHM2012 官方公布的 11 个 RUL 值逐个吻合**，
例如 Bearing1_7：本机 6.2750 h = 官方剩余 2.1028 h + 截断 4.1722 h。
产物：`data/processed/pronostia_rul_truth.json`、`pronostia_rul_timeline.csv`

### 3.2 特征与模型

```bat
.venv\Scripts\python.exe -m bfda_models.rul_features         :: 逐采样点因果特征（7 维）
.venv\Scripts\python.exe -m bfda_models.train_rul --epochs 120   :: LSTM / SVR / 指数拟合 + 分段误差
```

**应当得到**（`reports/rul_report.json`，训练 6 轴承 / 评估 11 轴承）：

| 模型 | 整体 MAE | 中前期 0~70% | 70~90% | 末期 90~100% | 覆盖率 |
|---|---|---|---|---|---|
| LSTM（主选） | **1.74 h** | 1.73 h | 1.62 h | 2.03 h | 100% |
| SVR 基线 | 3.05 h | 3.79 h | 1.70 h | 0.94 h | 100% |
| 指数拟合 | 2.84 h | 2.96 h | 3.66 h | 0.91 h | **6.3%** |

**两点必须说明**（否则数字会被误读）：
1. 指数拟合覆盖率仅 6.3% —— 它在趋势不显著时**按设计拒绝外推**（返回"无法预测"）。
   首版不加约束时，平坦段微斜率外推出 175 h 的 RUL，而轴承总寿命只有 1~7 h。
2. LSTM 最差段是**中前期**（MAE 1.73 h、偏差 −1.50 h），末期反而更稳。
   物理上合理：退化前兆不可见时本就没有信息。**这正是分段报误差的意义**。

### 3.3 在线预测器自检

```bat
.venv\Scripts\python.exe -m bfda.rul_predictor
```

**应当得到**：Bearing1_3 在 5.01 h 处（真值剩余 1.59 h）给出 0.27 h 预测，
预警等级升到「严重」；11 个测试轴承**截断时刻**点预测 **MAE 1.708 h**（与离线整体 MAE 1.74 h 一致，
说明在线与离线口径没有脱节）。

---

## 4. 预警口径（含一个否定结论）

```bat
.venv\Scripts\python.exe -m bfda_models.tune_hi_levels          :: 倍数口径扫描
.venv\Scripts\python.exe -m bfda_models.experiment_hi_variants  :: 6 个变体 × 8 个门槛
.venv\Scripts\python.exe -m bfda_models.compare_hi_normalization :: 因果 vs min-max
```

**结论**：
- **否定**：按"相对基线倍数"定档，10 个门槛（1.2~20 倍）在 6 个轴承上**全部于寿命
  0.05%~24% 触发**，即一开机就报，无区分力（`reports/hi_threshold_sweep.json`）。
- **替代**：RMS 通道 → 基线 MAD 标准化 → 滑动中值 51 → **连续 5 点越界才算触发**，
  门槛 z≥20 ⇒ 健康段（寿命前 50%）误报 **0/6**、末期（寿命后 20%）检出 **5/6**
  （`reports/hi_variant_experiment.json`）。
- 因果归一化 vs 全寿命 min-max 的单调性对比：均值 **0.5095 vs 0.3965**
  （`reports/hi_normalization_compare.json`）。
- **已知例外**：Bearing2_2 在寿命 53.0% 触发预警，其余 5 个在 92%~99%。属个体差异，文档中已点名。

---

## 5. 界面与打包

### 5.1 界面自检（无需显示器）

```bat
set QT_QPA_PLATFORM=offscreen
set PYTHONPATH=src
.venv\Scripts\python.exe -m bfda.gui.smoke
```

**应当得到**：七个页签构造成功、模型管理页读到模型、诊断一条件记录结论与真值一致、
导出 `reports/gui_smoke_report.docx` 与 `reports/gui_smoke.png`。

### 5.2 运行软件（源码方式）

```bat
set PYTHONPATH=src
.venv\Scripts\python.exe -m bfda.app
```

### 5.2.1 打包环境准备（`.venv-app`）—— **漏了会产出"能构建但一跑就崩"的包**

```bat
uv venv .venv-app
uv pip install --python .venv-app\Scripts\python.exe ^
    numpy scipy matplotlib PyQt5 onnxruntime ^
    scikit-learn joblib ^
    pyinstaller python-docx
```

⚠️ **`scikit-learn` 与 `joblib` 最容易漏，漏了后果最严重**：
`Diagnostician.load()` 用 joblib 反序列化 `diagnosis_rf.joblib`。
缺了它，**每次诊断都报 `No module named 'joblib'`，而且「绘制波形」「一键计算特征」
也会跟着崩**（那两个动作内部要访问模型 —— 已实测踩过）。

**自查方法**：构建日志里任何 `Hidden import '...' not found` 都要当**错误**看。
PyInstaller **不会**因为它找不到就中止构建 —— 它会照常产出一个跑不起来的包。

### 5.3 打包为免安装绿色包

> ⚠️ **必须在普通命令行窗口执行**，不能在任何受限沙箱里跑。
> 原因：PyInstaller 6.x 的依赖分析要用**命名管道**与子进程通信，
> 受限环境直接报 `PermissionError: [WinError 5]`（`PyInstaller\isolated\_parent.py`）。
> 这与 `RandomForest(n_jobs=-1)` 失败同源。

```bat
packaging\build.bat
```

脚本会：自检环境 → 清理旧产物 → 调用 `build_patched.py`（它包装 PyInstaller，
见下方"坑 1"）→ **对新包自动跑一次 `--selfcheck`** → 全过才打印 `BUILD OK`。
自检失败会明确打印 `BUILD PRODUCED AN EXE, BUT --selfcheck FAILED`，
**不会让你误以为包能用**。

> ⚠️ **两个 `build*.bat` 的区别与坑（这坑真的踩过）**
>
> - `build.bat` —— **纯 ASCII** 注释与提示，推荐用这个（实测解析错误数 0）。
> - `build-zh.bat` —— 中文注释版，**必须保存为 ANSI/GBK（CP936）**。
>
> 原因：**cmd.exe 按 OEM 代码页（简体中文 Windows 即 GBK）读取 `.bat` 文件**。
> 把含中文的脚本存成 UTF-8，中文字节会被错误解析，注释里的 `>nul`、`&`、`^` 等符号
> 会被当成命令，**整个批处理会被自己的注释切碎**，症状是刷屏一片
> "xxx 不是内部或外部命令"。第一版就是这么挂的。
> 处置：命令关键字全部用 ASCII，中文只出现在 `echo`/`rem` 且文件按 CP936 保存。

**构建期三个坑（已在 spec 与 build_patched 里处理，改之前请先读）**：

1. **PyInstaller 会强制先 import Qt，与 ORT 冲突**（**最硬的一颗钉子**）。
   它在 Windows 上为追踪 DLL 搜索路径，会把**所有收集到的包逐个 import 一遍**，
   而且**故意把 Qt 绑定排最前面**（源码 `building/build_main.py`）：

   ```python
   _QT_BINDINGS = ('PySide2', 'PyQt5', 'PySide6', 'PyQt6')
   import_packages = qt_packages + other_packages    # PyQt5 先，onnxruntime 后
   ```

   本项目 Qt 与 ORT 不能共存于同一进程 ⇒ 裸 `pyinstaller` 命令必然失败：

   ```
   SubprocessDiedError: Isolated subprocess crashed while importing package 'onnxruntime.capi'!
   ```

   ⇒ **不要直接调 pyinstaller**，走 `build.bat`（它调用 `packaging\build_patched.py`，
   后者把 onnxruntime 从 import 列表摘掉；ORT 原生文件由 spec 手动收集，不依赖 import）。

   > 两条**试过但失败**的路，留档避免重走：
   > ① `excludes=["onnxruntime"]` ⇒ 把整个真包连 native 库一起挡掉了，
   > 成品报 `No module named 'onnxruntime'`；
   > ② 手动收集原生文件但不禁 import ⇒ `find_binary_dependencies` 仍按**模块图**决定列表，
   > onnxruntime 只要被收集就会进去，照样崩。

2. **构建期桩已彻底废弃**。曾经用 `packaging/stubs/onnxruntime.py` 绕开冲突，
   但它**被收集阶段当成了 onnxruntime 的解析结果**，成品推理全废
   （报"这是构建期桩模块"）。现在的手段是 `launch.py` 顶层零重型 import
   （`import onnxruntime` 写在 `main()` 内），静态分析不执行函数体故分析期不加载它。
   自检里有**桩探测**守这一条。

3. **ONNX 外部权重** → `torch.onnx.export` 会把大权重写成同名 `.onnx.data` 旁挂文件，
   **必须一起打包**，否则目标机报 `model data file not found`。spec 里已列入 `MODEL_FILES`。

4. **Qt 与 ONNX Runtime 的运行时顺序** → 成品由
   `packaging/rthooks/rthook_ort_first.py` 强制**先加载 ORT**。
   顺序反了会报 `ImportError: DLL load failed while importing onnxruntime_pybind11_state`。

5. **PyQt5 自带的旧 VC++ 运行库会压垮 ORT**（2026-11-04 实测）。
   `PyQt5\Qt5\bin\` 里有 VS2019 16.6 时期（**14.26**，`built by: vcwrkspc`）的
   `msvcp140.dll` / `vcruntime140.dll` / `vcruntime140_1.dll`，spec 原先
   `_native_files("PyQt5", ...)` 把它们**原样收进包根**；与 onnxruntime 一起加载时，
   成品**启动即段错误**（连控制台版都零输出，只有 `console=True` + `debug=True`
   的引导器日志能看到它死在 `rthook_ort_first.py`）。
   处置：spec 收集 PyQt5 原生文件时**排除这几个名字**，改用 `System32` 的新版
   （当前 14.51）显式写入包根。

   > 定位手法（下次复现可照抄）：
   > `BFDA_CONSOLE=1 BFDA_DEBUG=1 BFDA_DIST=.tmp/dist_dbg .venv-app\Scripts\python.exe packaging\build_inproc.py`
   > → 运行产物看 `[PYI-…] LOADER: running rthook_ort_first.py` 的下一行是否消失。
   > 再用 `md5sum` 全量比对新旧包，差异应当只剩 `base_library.zip` 与三个运行库 DLL。

**产物（可执行文件与目录名是 ASCII，界面文本是中文）**：

```
dist\BearingFaultDiagnosis\BearingFaultDiagnosis.exe
```

> 为什么文件用 ASCII 名：中文名会在 cmd / PyInstaller 的日志管道里反复乱码，排错成本高。
> **软件窗口标题、界面、报告内容全是中文**，那部分由 Qt/Word 负责，不受影响。

### 5.4 干净机验收

1. 把 `dist\BearingFaultDiagnosis` 整个文件夹拷到一台**没装过 Python** 的 Win10/11
   （或右键 → 发送到 → 压缩文件夹，拷 zip）；
2. 解压到任意目录（**不需要管理员权限**）；
3. **先自检**（推荐）：打开 `cmd`，进入解压目录执行
   ```bat
   BearingFaultDiagnosis.exe --selfcheck
   ```
   会在同目录生成 `selfcheck_report.txt`，里面逐项打印：

   | 检查项 | 验证了什么 |
   |---|---|
   | 资源定位 | 模型 6 个 + 推理元数据 + 数据集清单都在包里 |
   | ONNX Runtime 装载 | **Qt ↔ ORT 的 import 顺序处理正确**（这一步最容易在别人机器上翻车） |
   | 诊断推理 | 双头 CNN 与手工特征 RF 两条路径都出结论 |
   | 输入合理性检查 | 喂 3000 rpm 时**确实报警**、1796 rpm 时**不报警**（防止"永远说没问题"） |
   | 寿命预测 | RUL 模型装载并完成一次前向 |
   | 界面构造 | 七个页签能建起来 |
   | 报告导出 | `.docx` 能生成 |

   全部 `[PASS]` ⇒ **这台机器能正常用本软件**。
4. 再双击 `BearingFaultDiagnosis.exe` → 「数据管理」导入一个 `.mat` →
   「故障诊断」点「诊断当前文件」；
5. 确认给出类型 + 置信度 + 严重度 + 载荷档，并且**警告区里没有"超出适用范围"**。

> `--selfcheck` 是给**目标机**准备的：开发者机器上有源码树、有 venv，
> 掩盖问题的可能性太大；只有在一台干净机器上跑通，才算真的验证了"解压即用"。

---

## 6. 复现失败时先查这四处

| 症状 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: bfda` | 没设 `PYTHONPATH` | `set PYTHONPATH=%CD%\src`（打包后由 `launch.py` 自动处理） |
| `PermissionError [Errno 13]` 在 mkdtemp | 环境坑 2 | 把 `pylib/` 加进 `PYTHONPATH` |
| `ImportError: DLL load failed ... onnxruntime_pybind11_state` | import 顺序反了 | 先 `import onnxruntime`，再 `import PyQt5`（`bfda/app.py` 已固化） |
| `OSError [WinError 1114] ... c10.dll` | 用 torch 与 Qt 同进程 | 不要这样做；推理一律走 ONNX（见 §2.3） |
| `SubprocessDiedError ... importing 'onnxruntime.capi'`（打包时） | 分析期加载了 Qt | 确认 `packaging/stubs/` 存在于 `pathex` 最前 |

## 单元测试（pytest）

```bash
cd "D:\deepseek haness work\bearing-fault-system"
set PYTHONPATH=src
.venv\Scripts\python.exe -m pytest -q            # 146 项，约 5 秒
.venv\Scripts\python.exe -m pytest -k verdict    # 只跑融合判定
```

三层验证的分工：

| 命令 | 项数 | 需要什么 | 测什么 |
|---|---|---|---|
| `pytest` | 138 | 源码 + 模型 | 纯逻辑（标签、特征、判定、校准、严重度、解析、路径、RUL 校准与任务接口） |
| `python -m bfda.gui.dropcheck` | 141 | 源码 + Qt + CWRU 数据 | 拖放/输入格式（含 `.csv`）/可信度字段/界面行为 |
| `python -m bfda.gui.historycheck` | 12 | 同上 | 批量报告生成与读回 |
| `BearingFaultDiagnosis.exe --selfcheck` | 11 | **只要发布包本身** | 交付现场能不能跑 |

`selfcheck` 故意不依赖 pytest：它要在别人的机器上、没有任何开发依赖时也能执行。

---

## 论文表 6/7 的复现入口（训练集寿命先验）

论文表 6、表 7 不使用测试轴承的真实总寿命做小时换算，而是用训练集同工况寿命中位数。
对应入口只加载固定检查点与处理后的特征，不重新训练：

```bash
cd "D:\deepseek haness work\bearing-fault-system"
set PYTHONPATH=src
.venv\Scripts\python.exe reports\paper_doc\analyze_revision.py
# Windows cmd 设置变量：
set BFDA_RUL_ONLY=1
.venv\Scripts\python.exe reports\paper_doc\analyze_revision.py
```

- 输入：`models/rul_lstm.pt`、`data/processed/pronostia_features.npz`、
  `data/processed/pronostia_features_meta.json`
- 输出：`reports/paper_doc/revision_metrics_rul.json`
- 数据版本：PRONOSTIA/FEMTO 的 `Learning_set`（训练）、`Test_set`（截断评估）、
  `Full_Test_Set`（推导失效真值）；`T_fail = 完整序列记录数 × 10 s`。
- 11 条截断测试序列扣除每条最初 63 个无法构成完整输入窗的时点后，合计 13266 个有效预测时点。
- 共同可比子集为 LSTM、SVR、指数拟合都给出数值的 839 个时点；指数拟合覆盖率约 6.3%。

仓库里由 `train_rul` 默认流程生成的 `reports/rul_report.json` 使用测试轴承真实
`fail_seconds` 换算，只可作为“事先知道总寿命”的历史对照，不是论文表 6/7 的口径。
