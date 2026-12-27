# -*- coding: utf-8 -*-
"""PyInstaller 打包配置。

产物形态：**onedir**（一个文件夹），外层再压 zip。选 onedir 而不是 onefile：
    1. onefile 每次启动要把几百 MB 解压到临时目录，冷启动 10~30 s；
    2. onefile 的临时目录机制会撞上本项目环境里的 `mkdtemp(0o700)` 权限坑（见决策记录 B1）；
    3. "下载压缩包后解压即用"本身也不要求单文件。

═══════════════════════════════════════════════════════════════════════════════
★ 构建期最容易翻车的一点：**PyQt5 与 ONNX Runtime 不能在同一进程里共存**
  （Qt 先加载后，ORT 的 pybind 扩展 DLL 初始化失败；反之亦然。实测见决策记录 §J1/§J2）

  而 PyInstaller 有两处会**真的 import 包**：
    (a) 静态分析入口文件的顶层 import；
    (b) `find_binary_dependencies` —— 为了查每个二进制的依赖，会 import 收集到的包。

  所以本 spec 采取三条措施，缺一条就会在建包时报
  `SubprocessDiedError ... importing 'onnxruntime.capi'` 或直接段错误：
    1. 入口 `launch.py` **顶层零重型 import**（onnxruntime 的 import 写在函数体内，
       静态分析只做 AST 解析、不执行函数体）；
    2. **PyQt5 与 onnxruntime 的二进制一律手动收集**（下面的 `_native_files()`），
       不用 `collect_dynamic_libs` —— 那个函数会让 (b) 去 import 它们；
    3. 运行期顺序由 `rthooks/rthook_ort_first.py` 保证（Qt 之前先载入 ORT）。
═══════════════════════════════════════════════════════════════════════════════
"""
import importlib.util
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).resolve().parent          # noqa: F821  (PyInstaller 注入)

APP_NAME = "BearingFaultDiagnosis"


def _pkg_dir(name: str) -> Path | None:
    """用 `find_spec` 定位包目录 —— **不 import 包本身**。

    这是关键：`import onnxruntime` 会加载其 pybind 扩展；在已经加载过 Qt 的进程里
    会直接崩。`find_spec` 只读文件系统，安全。
    """

    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(list(spec.submodule_search_locations)[0])
    return Path(spec.origin).parent if spec.origin else None


def _native_files(pkg: str, suffixes: tuple[str, ...]) -> list[tuple[str, str]]:
    """把包内的原生文件（dll/pyd/so）按**包内相对路径**收集为 binaries。"""

    base = _pkg_dir(pkg)
    if base is None:
        print(f"[warn] 找不到包 {pkg}，跳过其原生文件收集")
        return []
    out: list[tuple[str, str]] = []
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in suffixes:
            rel = p.relative_to(base).parent.as_posix()
            dest = pkg if rel == "." else f"{pkg}/{rel}"
            out.append((str(p), dest))
    return out


# ---------------- 资源：模型 + 推理元数据（归一化参数必须随模型走）
datas: list[tuple[str, str]] = []
MODEL_FILES = (
    "cnn1d_multitask.onnx", "diagnosis_onnx_meta.json",
    "diagnosis_rf.joblib", "handcrafted_features.json",
    "diagnosis_calibration.json",     # 温度校准参数（缺了会退化为未校准，不崩）
    "rul_lstm.onnx", "rul_onnx_meta.json",
    # ⚠️ ONNX 的**外部权重文件**必须一起带上：torch.onnx.export 默认把大权重写成同名
    #     `.onnx.data` 旁挂文件，只拷 .onnx 会导致 ORT 加载时报
    #    "model data file not found"。
    "cnn1d_multitask.onnx.data", "rul_lstm.onnx.data",
)
MODELS = ROOT / "models"
for name in MODEL_FILES:
    p = MODELS / name
    if p.exists():
        datas.append((str(p), "models"))
    elif not name.endswith(".onnx.data"):
        print(f"[warn] 缺少模型文件 {p}")

# 数据清单与评估报告：软件"模型管理"页与批量报告要读它们
#
# ★ 审查 #4：清单里每条记录的 `path` 是**开发机绝对路径**（实测 65 处含 Users\SAD）。
#   直接打包 = 泄露开发机目录结构。但**不能删这个字段** —— 自检的「范围断言」
#   靠它判断记录属于哪个子集（`12k Drive End…` / `Normal Baseline` / `Fan End`）。
#   所以打包时生成一份**相对化副本**：前缀换成 `<CWRU_ROOT>`，子集名及之后原样保留。
import json as _json
import tempfile as _tempfile

_SUBSET_MARKERS = ("12k Drive End Bearing Fault Data", "48k Drive End Bearing Fault Data",
                   "Normal Baseline", "Fan End Bearing Fault Data")


def _sanitize_manifest(src, dst_dir):
    """读入清单，把绝对路径相对化，写到 dst_dir 并返回路径。"""

    from pathlib import Path as _P

    man = _json.loads(_P(src).read_text(encoding="utf-8"))
    n_fixed = 0
    # records 与 excluded_batch_b 都带绝对 path —— 两处都要处理，
    # 只改 records 会留下 8 条批 B 记录的本机路径（实测就是漏在这里）。
    _all = list(man.get("records", [])) + list(man.get("excluded_batch_b", []))
    for rec in _all:
        raw = str(rec.get("path", "")).replace("\\", "/")
        hit = next((m for m in _SUBSET_MARKERS if m in raw), None)
        if hit:
            rec["path"] = "<CWRU_ROOT>/" + raw[raw.index(hit):]
            n_fixed += 1
        elif raw:
            rec["path"] = _P(raw).name          # 实在认不出就只留文件名
            n_fixed += 1
    man["source_root"] = "<CWRU_ROOT>（打包时相对化）"
    man["path_note"] = ("发布包内的 path 已相对化：前缀 <CWRU_ROOT> 代替开发机绝对路径；"
                        "自检仍可据此判断记录所属子集")
    _P(dst_dir).mkdir(parents=True, exist_ok=True)
    out = _P(dst_dir) / "dataset_manifest.json"
    out.write_text(_json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[spec] 训练清单已相对化：{n_fixed} 条记录的 path")
    return out


for name in ("dataset_manifest.json",):
    _src = ROOT / "data" / "processed" / name
    if _src.exists():
        _san = _sanitize_manifest(
            _src, __import__("pathlib").Path(_tempfile.gettempdir()) / "bfda_pkg_sanitized")
        datas.append((str(_san), "data/processed"))
for name in ("diagnosis_multitask.json", "diagnosis_handcrafted.json", "rul_report.json",
             "onnx_export_consistency.json", "method_comparison.json",
             "ensemble_comparison.json", "dataset_plan.md", "hi_variant_experiment.json",
             "model_evidence.json", "rul_interval_coverage.json"):
    p = ROOT / "reports" / name
    if p.exists():
        datas.append((str(p), "reports"))
p = ROOT / "docs" / "decisions-bearing-fault-diagnosis-app.md"
if p.exists():
    datas.append((str(p), "docs"))
p = ROOT / "docs" / "diagnosis-guide.html"
if p.exists():
    datas.append((str(p), "docs"))

# ---------------- 原生库：手动收集（不触发 import）
binaries: list[tuple[str, str]] = []

# ★ VC++ 运行库必须**排除 PyQt5/Qt5/bin 自带的那一份**：
#   Qt5/bin 里带的是 VS2019 16.6 时期（14.26，`built by: vcwrkspc`）的
#   msvcp140/vcruntime140/vcruntime140_1。把它们和 onnxruntime 一起收进包后，
#   实测 exe **启动即段错误**（用 `--debug` 引导器日志定位到 `rthook_ort_first.py`
#   导入 onnxruntime 那一行）。改为统一使用系统 System32 里的新版运行库后正常。
_MSVC_RUNTIME = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll")


def _is_msvc_runtime(src: str) -> bool:
    return Path(src).name.lower() in _MSVC_RUNTIME


binaries += [(src, dest) for src, dest in _native_files("PyQt5", (".dll", ".pyd", ".so"))
             if not _is_msvc_runtime(src)]
binaries += _native_files("onnxruntime", (".dll", ".pyd", ".so"))

# 显式带上系统版运行库（放在包根，与 Python 的 DLL 同级）
_sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
for _name in _MSVC_RUNTIME:
    _p = _sys32 / _name
    if _p.exists():
        binaries.append((str(_p), "."))
    else:
        print(f"[warn] 系统缺少 {_name}，运行库将由其它来源提供")

# Qt 的资源文件（platforms/*.dll 等插件）与 PyQt5 的 sip 等
datas += collect_data_files("PyQt5", excludes=["**/*.pyi", "**/Qt5/bin/**"])

# ---------------- 纯 Python 依赖：显式声明（入口顶层不 import，静态分析看不见）
hiddenimports = [
    # 应用自身（含"按钮里才导入"的模块）
    "bfda", "bfda.app", "bfda.config", "bfda.labels", "bfda.features",
    "bfda.inference", "bfda.ort_backend", "bfda.rul_predictor", "bfda.selfcheck",
    # 可信度增强层（校准 / 模糊严重度）：推理时被 inference 顶层导入，
    # 显式声明防止某些静态分析路径漏收。
    "bfda.calibration", "bfda.severity",
    "bfda.gui", "bfda.gui.main_window", "bfda.gui.report", "bfda.gui.history_report",
    "bfda.gui.theme",
    "bfda.gui.plain",   # 结论卡片的大白话翻译层（函数内导入，静态分析不一定抓到）
    "bfda.data", "bfda.data.inventory", "bfda.data.pronostia", "bfda.data.windows",
    "bfda.signal", "bfda.signal.envelope", "bfda.signal.fault_freq",
    # 模型子包（已从 bfda 里独立出来）：应用运行时只会用到这几个
    # `health` / `rul_features` / `rul_net` 都要打包；`train_baselines` 是
    # `bfda.features` 里函数内导入的基线特征，必须显式声明。
    # ⚠️ 不要加 multitask / cnn1d / train_*：它们依赖 torch（已在 excludes），
    #    加进来只会把用不到的模块塞进包并刷一堆 "hidden import torch not found"。
    "bfda_models", "bfda_models.health", "bfda_models.rul_features",
    "bfda_models.rul_net", "bfda_models.train_baselines",
    # Qt
    "PyQt5", "PyQt5.QtCore", "PyQt5.QtGui", "PyQt5.QtWidgets", "PyQt5.sip",
    # ONNX Runtime（**必须显式声明**：入口里是函数体内 import，静态分析找不到）
    "onnxruntime", "onnxruntime.capi", "onnxruntime.capi._pybind_state",
    # 手工特征随机森林：joblib 反序列化 + sklearn 内部模块
    # （`joblib` 漏掉过一次，成品报 ModuleNotFoundError 且连带"绘制波形"也崩 —— 见 §J19）
    # ⚠️ `joblib` 与 `sklearn` **必须已装在 .venv-app 里**，否则下面这些 hiddenimport
    #    会被报 "not found"，而且**不会让构建失败** —— 成品照样产出，一跑就崩。
    #    这就是 §J19 那次事故的本质：spec 写对了，环境里根本没装这个包。
    "joblib", "joblib.numpy_pickle", "joblib.externals.loky",
    # joblib.externals.cloudpickle 只被 joblib 内部按需重导出，静态分析找不到它，
    # 实测缺它不影响运行；列出来只会刷一条 ERROR 噪音，故不列。
    "sklearn", "sklearn.base", "sklearn.ensemble", "sklearn.ensemble._forest",
    "sklearn.tree", "sklearn.tree._classes", "sklearn.tree._tree",
    "sklearn.utils", "sklearn.utils._bunch", "sklearn.utils._typedefs",
    "sklearn.utils._heap", "sklearn.utils._sorting", "sklearn.utils._vector_sentinel",
    "sklearn.utils.validation", "sklearn.utils.parallel",
    # 数值与绘图
    "numpy", "scipy", "scipy.signal", "scipy.signal.windows", "scipy.ndimage",
    "scipy.io", "scipy.io.matlab", "scipy.stats", "scipy.fft",
    "matplotlib", "matplotlib.figure", "matplotlib.font_manager",
    "matplotlib.backends.backend_qt5agg", "matplotlib.backends.backend_agg",
    "matplotlib.pyplot",
    # Excel 输入：openpyxl 读取 .xlsx，xlrd 读取 .xls
    "openpyxl", "openpyxl.workbook", "openpyxl.worksheet.worksheet",
    "openpyxl.reader.excel", "openpyxl.cell._reader", "et_xmlfile", "xlrd",
    # Word 报告
    "docx", "docx.shared", "docx.oxml.ns", "docx.enum.text", "docx.api",
    "lxml", "lxml.etree", "lxml._elementpath",
    "PIL", "PIL.Image", "PIL._tkinter_finder",
    "csv", "json",
]

excludes = [
    # 明确排掉的大件：装了也不用（推理链路已与它们解耦，见决策记录 J3）
    "torch", "torchvision", "torchaudio", "torchinductor",
    "pandas",
    # ⚠️ **绝不能**把 "onnxruntime" 或 "PyQt5" 写进 excludes：
    #    实测那样会把**整个包**（含 native 库）都挡掉，成品一跑就报 No module named。
    "matplotlib.tests", "numpy.tests", "scipy.tests", "pydoc_data",
    "PyQt5.QtWebEngineWidgets", "PyQt5.QtWebEngineCore", "PyQt5.QtQml", "PyQt5.QtQuick",
    "PyQt5.Qt3DCore", "PyQt5.QtMultimedia", "PyQt5.QtBluetooth", "PyQt5.QtDesigner",
    "PyQt5.QtNetwork", "PyQt5.QtSql", "PyQt5.QtTest", "PyQt5.QtXml",
    "tkinter", "test",
]

a = Analysis(                                   # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    # 运行时钩子：成品启动时先载入 ONNX Runtime，再拉起 Qt（顺序不可交换，见 J2）
    runtime_hooks=[str(ROOT / "packaging" / "rthooks" / "rthook_ort_first.py")],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data)                # noqa: F821

exe = EXE(                                      # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=(os.environ.get("BFDA_DEBUG") == "1"),    # =1 打印引导器/导入调试信息（排查启动崩溃用）
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                                  # UPX 拖慢启动且偶发误杀 DLL
    console=(os.environ.get("BFDA_CONSOLE") == "1"),   # 桌面程序不弹黑窗（=1 仅用于排查崩溃）
)

coll = COLLECT(                                 # noqa: F821
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)
