"""项目级路径与常量。

所有路径集中在这里，避免脚本里散落硬编码。

★ 打包后的路径规则：优先用环境变量 `BFDA_HOME`（打包入口 `packaging/launch.py` 会设置），
否则按源码树位置推断。这样同一套代码在"源码运行"与"解压即用的绿色包"里都能定位到
`models/`、`reports/` —— 否则对方解压后会因为找不到模型而启动失败。
"""

import os
import sys
from pathlib import Path


def _project_root() -> Path:
    """确定软件根目录（模型、报告、数据都相对它定位）。

    ★ 来自成品排查的教训：这里一旦解析错，症状是"导入模型失败"的弹窗，
    而弹窗当初只说"请在根目录运行训练脚本"，**完全没暴露它实际找了哪个目录**
    —— 用户和我都无从下手。所以按"最可靠 → 最猜测"排序，并提供 `describe_paths()`
    把结果写进报错信息：

        1. `BFDA_HOME` 环境变量（打包入口 launch.py 会设，优先级最高）
        2. 冻结运行（PyInstaller）：`sys._MEIPASS` / exe/_internal / exe 同级
        3. 源码树推断（本文件位于 <root>/src/bfda/ 下）
    """

    env = os.environ.get("BFDA_HOME")
    if env:
        p = Path(env)
        if p.exists():
            return p

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for cand in (Path(getattr(sys, "_MEIPASS", exe_dir)), exe_dir / "_internal", exe_dir):
            if (cand / "models").exists():
                return cand
        return exe_dir

    here = Path(__file__).resolve()
    for cand in (here.parents[2], here.parents[1], here.parent):
        if (cand / "models").exists() or (cand / "src").exists():
            return cand
    return here.parents[2]


PROJECT_ROOT = _project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def describe_paths() -> str:
    """把路径解析结果拼成可读文本，**用于报错与自检**。

    报错信息里必须带上这些路径 —— 只说"请在根目录运行训练脚本"等于没说。
    """

    return "\n".join([
        f"PROJECT_ROOT  = {PROJECT_ROOT}",
        f"MODELS_DIR    = {MODELS_DIR}   (存在: {MODELS_DIR.exists()})",
        f"PROCESSED_DIR = {PROCESSED_DIR}   (存在: {PROCESSED_DIR.exists()})",
        f"REPORTS_DIR   = {REPORTS_DIR}",
        f"BFDA_HOME     = {os.environ.get('BFDA_HOME', '(未设置)')}",
        f"frozen        = {getattr(sys, 'frozen', False)}",
        f"executable    = {getattr(sys, 'executable', '?')}",
    ])

# --- CWRU 原始数据集（只在训练/重建清单时需要，**运行诊断不需要**）---
# ★ 审查 #4：原来把开发者本机路径写死在源码里 —— 换一台机器就崩，
#   而且这个路径会被写进 dataset_manifest.json，进而打进发布包，泄露开发机目录结构。
#   现在优先读环境变量，其次按相对项目根的常见位置探测，都没有就报清楚该怎么配。
def _find_cwru_root() -> Path | None:
    import os

    env = os.environ.get("BFDA_CWRU_ROOT")
    if env and Path(env).exists():
        return Path(env)
    fixed = (PROJECT_ROOT / "data" / "raw" / "CRWU",
             PROJECT_ROOT / "CRWU",
             Path.home() / "Downloads" / "CRWU")
    for cand in fixed:
        if cand.exists():
            return cand
    # 容忍"下载下来带一层中文目录"的情况：Downloads / Desktop 下任意 *CRWU 目录
    for base in (Path.home() / "Downloads", Path.home() / "Desktop"):
        if not base.exists():
            continue
        try:
            for cand in base.glob("*CRWU*"):
                if (cand / "12k Drive End Bearing Fault Data").exists():
                    return cand
                nested = cand / "CRWU"
                if nested.exists():
                    return nested
        except OSError:
            continue
    return None


CWRU_ROOT: Path = _find_cwru_root() or Path(
    os.environ.get("BFDA_CWRU_ROOT", "") or "<<未配置：请设置环境变量 BFDA_CWRU_ROOT>>")
CWRU_12K_DE = CWRU_ROOT / "12k Drive End Bearing Fault Data"
CWRU_NORMAL = CWRU_ROOT / "Normal Baseline"

# --- 诊断输入的格式（**单一来源**，界面与读取层都引这里）---
# 加一种格式只改这一处，避免"能拖但不能选"这类前后不一致。
SIGNAL_SUFFIXES: tuple[str, ...] = (".mat", ".xls", ".xlsx", ".csv")
# 文件选择对话框用的过滤器：MATLAB / Excel / CSV 分列，另给"全部支持的格式"
SIGNAL_FILTER = ("振动数据 (*.mat *.xls *.xlsx *.csv);;MATLAB 数据 (*.mat);;"
                 "Excel 数据 (*.xls *.xlsx);;CSV 数据 (*.csv);;所有文件 (*)")

# --- PRONOSTIA / FEMTO（已下载解压到 data/raw/pronostia）---
PRONOSTIA_ROOT = RAW_DIR / "pronostia"
PRONOSTIA_LEARNING = PRONOSTIA_ROOT / "Learning_set"      # 6 个轴承，完整寿命
PRONOSTIA_TEST = PRONOSTIA_ROOT / "Test_set"              # 11 个轴承，官方截断点
PRONOSTIA_FULL_TEST = PRONOSTIA_ROOT / "Full_Test_Set"    # 11 个轴承，完整到失效

# --- 采样与切窗（决策 D8：非重叠切分，合计 1168 样本）---
FS_12K = 12_000
WINDOW = 4096
WINDOW_STEP = 4096

FS_PRONOSTIA = 25_600
PRONOSTIA_SAMPLE_LEN = 2560   # 每次采集 0.1 s
PRONOSTIA_INTERVAL_S = 10.0   # 每 10 秒采一次

# --- 6205-2RS 几何参数（理论特征频率用）---
BEARING = {
    "name": "6205-2RS",
    "n_balls": 9,
    "ball_dia_mm": 7.94,
    "pitch_dia_mm": 39.04,
    "contact_angle_deg": 0.0,
}

# --- 诊断类别 ---
CLASSES = ["Normal", "IR", "OR", "Ball"]
CLASS_NAMES_ZH = {
    "Normal": "正常",
    "IR": "内圈故障",
    "OR": "外圈故障",
    "Ball": "滚动体故障",
}
