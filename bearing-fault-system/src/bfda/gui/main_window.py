"""PyQt5 界面主窗口（决策 D12 + D19 + D20）。

六个页签对齐报告表 9 的功能清单，其中"特征计算"按 D19 并进信号可视化页：

    数据管理    导入 .mat / 选择 PRONOSTIA 轴承文件夹，展示记录元数据与标签
    信号可视化  时域波形、FFT 频谱、包络谱、STFT 频谱图 + 一键特征计算
    故障诊断    单条与批量诊断、置信度、严重度、载荷工况、双路径结论
    寿命预测    健康指标曲线、预警等级、RUL 点预测与区间
    模型管理    模型加载状态与版本信息（**只读**；D6 明确软件内不做训练）
    报告导出    诊断与预测结果导出为 .docx / CSV / 图片

线程取舍：沙箱禁止命名管道，多进程会直接报 WinError 5（§I5），
所以全部走**主线程同步计算**，批处理时用 `processEvents()` 刷新界面。
本项目单条诊断 < 1 s、单个轴承寿命分析 < 30 s，同步完全够用，也少一类难以复现的并发 bug。
"""

from __future__ import annotations

import csv
import json
from math import isfinite
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

# ⚠️ 顺序纪律：import PyQt5 之前必须已经载入 onnxruntime。
# 实测 PyQt5 → onnxruntime 会报 "ImportError: DLL load failed while importing
# onnxruntime_pybind11_state"（或直接 access violation 崩溃）。
# 正式入口 bfda/app.py 与自检 bfda/gui/smoke.py 都先 import onnxruntime，
# **不要为了"整理导入顺序"把这两处挪位**。
from PyQt5.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QPainter,
    QPalette,
)
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..config import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, REPORTS_DIR
from ..data.windows import SIZE_CLASSES, WINDOW
from ..inference import Diagnostician
from ..labels import SIZE_NAMES, STATE_NAMES
from ..signal.envelope import bandpass, envelope
from ..signal.fault_freq import characteristic_frequencies

FS_DEFAULT = 12_000
# 顶层导入（而非函数内导入）：打包器的静态分析可能看不到函数体里的 import，
# 而这个模块一旦缺失，成品点击诊断就会崩。
from . import plain
from .tasks import diagnose_many, diagnose_one, rul_run  # noqa: E402
from .theme import apply_theme  # noqa: E402
from .worker import run_task  # noqa: E402,E402  （放在常量前，保持与下方定义同层）

def _md_to_html(text: str) -> str:
    """把极简 markdown 转成 Qt 能渲染的 HTML。

    只支持两件事：`**粗体**` 和换行。**先转义再做替换**，
    避免正文里的 `<` `&` 破坏 HTML 结构。

    为什么需要它：界面里到处写的是 `**重点**`，但 QLabel / QPlainTextEdit
    都不认 markdown —— 用户看到的是一堆星号。
    """

    import html as _html

    out = _html.escape(text, quote=False)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out, flags=re.S)
    return out.replace("\n", "<br>")


def _model_evidence() -> dict:
    """读取大修复算的紧凑证据（样本外校准、RF 三折、寿命基线/区间）。

    文件不存在或损坏时返回空字典，界面自动回退到旧的同批指标文案。
    """

    p = REPORTS_DIR / "model_evidence.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _model_doc_html(lines: list[str]) -> str:
    """把模型页的轻量标记整理成可读的章节结构，不引入新的内容来源。"""

    import html as _html

    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            out.append('<div style="height:8px"></div>')
            continue
        if line.startswith("==="):
            title = _html.escape(line.strip("= ").strip(), quote=False)
            out.append(f"<h2>{title}</h2>")
            continue
        if line.startswith("◆"):
            title = _html.escape(line.lstrip("◆").strip(), quote=False)
            out.append(f"<h3>{title}</h3>")
            continue
        indent = min((len(raw) - len(raw.lstrip(" "))) // 3, 5)
        body = _md_to_html(line)
        out.append(f'<p style="margin-left:{indent * 10}px">{body}</p>')
    return "".join(out)


def diagnosis_guide_candidates() -> list[Path]:
    """列出所有可能存放独立原理图的路径，兼容源码运行与解压后的发行包。"""

    import sys

    roots: list[Path] = []
    env = os.environ.get("BFDA_HOME")
    if env:
        roots.append(Path(env))
    roots.append(PROJECT_ROOT)
    roots.append(Path(__file__).resolve().parents[3])

    exe_dir = Path(sys.executable).resolve().parent
    roots.extend([exe_dir, exe_dir / "_internal"])
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass))
    roots.append(Path.cwd())

    out: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        candidate = (root / "docs" / "diagnosis-guide.html").resolve()
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            out.append(candidate)
    return out


def diagnosis_guide_path() -> Path | None:
    """返回实际存在的原理图文件；不存在时返回 None。"""

    return next((p for p in diagnosis_guide_candidates() if p.is_file()), None)


#: 常见浏览器的相对安装路径，按优先级排列（先 Edge，Windows 自带）。
_BROWSER_RELATIVE_PATHS: tuple[tuple[str, str], ...] = (
    ("Microsoft Edge", r"Microsoft\Edge\Application\msedge.exe"),
    ("Google Chrome", r"Google\Chrome\Application\chrome.exe"),
    ("Mozilla Firefox", r"Mozilla Firefox\firefox.exe"),
)

_BROWSER_REGISTRY_KEYS: tuple[tuple[str, str], ...] = (
    ("msedge.exe", "Microsoft Edge"),
    ("chrome.exe", "Google Chrome"),
    ("firefox.exe", "Mozilla Firefox"),
)


def _registry_browsers() -> list[tuple[str, Path]]:
    """从 Windows 注册表 App Paths 读出浏览器真实安装位置。"""

    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:                                        # pragma: no cover
        return []

    out: list[tuple[str, Path]] = []
    for exe_name, label in _BROWSER_REGISTRY_KEYS:
        subkey = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    value, _ = winreg.QueryValueEx(key, "")
            except OSError:
                continue
            candidate = Path(str(value).strip().strip('"'))
            if candidate.is_file():
                out.append((label, candidate))
                break
    return out


def browser_executables() -> list[tuple[str, Path]]:
    """列出本机可用浏览器（名称 + 可执行文件），供直接启动。

    只读取环境变量与注册表，不启动任何进程；找不到时返回空列表，
    调用方继续走系统文件关联的回退路径。
    """

    found: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for base in (os.environ.get("PROGRAMFILES"),
                 os.environ.get("PROGRAMFILES(X86)"),
                 os.environ.get("PROGRAMW6432"),
                 os.environ.get("LOCALAPPDATA")):
        if not base:
            continue
        for label, rel in _BROWSER_RELATIVE_PATHS:
            exe = Path(base) / rel
            key = os.path.normcase(str(exe))
            if key in seen or not exe.is_file():
                continue
            seen.add(key)
            found.append((label, exe))
    for label, exe in _registry_browsers():
        key = os.path.normcase(str(exe))
        if key not in seen:
            seen.add(key)
            found.append((label, exe))
    return found


def _document_window_open(title_hint: str, timeout: float = 2.0) -> bool:
    """等待出现标题包含 `title_hint` 的可见顶层窗口。

    为什么需要它：`subprocess.Popen` 只代表"进程创建成功"。当浏览器被策略
    拦截、文件关联指向失效应用时，进程会立刻退出，界面却拿到"成功"，
    用户看到的就是"点了没反应"。这里用标题做一次实证，只有真出现窗口
    才算打开成功；否则继续回退，最终给出可操作的提示。
    """

    if os.name != "nt":
        return True
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:                                        # pragma: no cover
        return True

    user32 = ctypes.windll.user32
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]

    matched: list[str] = []

    def _visit(hwnd, _lparam):                                 # noqa: ANN001
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if title_hint and title_hint in buf.value:
            matched.append(buf.value)
            return False
        return True

    callback = callback_type(_visit)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        matched.clear()
        user32.EnumWindows(callback, 0)
        if matched:
            return True
        time.sleep(0.2)
    return False


def open_local_document(path: Path) -> str:
    """打开本地 HTML，并在确认窗口真的出现后才返回打开方式。

    为什么不能只调 `QDesktopServices.openUrl`：它依赖系统的文件关联，
    关联缺失或指向已失效的应用时只返回 False，界面看起来毫无反应。

    顺序：直接启动已安装的浏览器 → Windows Shell → Qt → Python 浏览器接口。
    每一步都用窗口标题做实证，避免"命令返回成功、实际什么也没打开"。
    """

    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"文件不存在：{target}")

    errors: list[str] = []
    uri = target.as_uri()
    hint = _guide_title_hint(target)

    for label, exe in browser_executables():
        try:
            subprocess.Popen([str(exe), uri], close_fds=True)
        except OSError as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            continue
        if _document_window_open(hint, 2.0):
            return f"{label}（{exe.name}）"
        errors.append(f"{label}: 已启动但未检测到页面窗口")

    if os.name == "nt" and hasattr(os, "startfile"):
        try:
            os.startfile(str(target))                          # type: ignore[attr-defined]
            if _document_window_open(hint, 1.5):
                return "Windows Shell"
            errors.append("Windows Shell: 已调用但未检测到页面窗口")
        except OSError as exc:
            errors.append(f"Windows Shell: {type(exc).__name__}: {exc}")

    try:
        if QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))) \
                and _document_window_open(hint, 1.2):
            return "Qt Desktop Services"
        errors.append("Qt Desktop Services: 未注册可处理该文件的程序")
    except Exception as exc:                                   # noqa: BLE001
        errors.append(f"Qt Desktop Services: {type(exc).__name__}: {exc}")

    try:
        import webbrowser

        if webbrowser.open(uri, new=2) and _document_window_open(hint, 1.0):
            return "默认浏览器"
        errors.append("默认浏览器: 系统未返回成功或未出现窗口")
    except Exception as exc:                                   # noqa: BLE001
        errors.append(f"默认浏览器: {type(exc).__name__}: {exc}")

    raise OSError("无法打开浏览器；" + "；".join(errors))


def _guide_title_hint(path: Path) -> str:
    """从 HTML 的 <title> 取一段标题，用于确认浏览器窗口已经打开。"""

    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")[:4000]
    except OSError:
        return ""
    match = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
    if not match:
        return ""
    title = re.sub(r"\s+", "", match.group(1))
    # 取前 8 个字符做匹配：窗口标题可能被浏览器追加后缀或截断。
    return title[:8]


def reveal_in_explorer(path: Path) -> bool:
    """在资源管理器中选中该文件，作为打开失败时仍然可见的兜底动作。"""

    target = Path(path).resolve()
    if os.name != "nt":
        return False
    try:
        subprocess.Popen(["explorer", f"/select,{target}"], close_fds=True)
        return True
    except OSError:
        return False


STATE_ZH = {"Normal": "正常", "IR": "内圈故障", "OR": "外圈故障", "Ball": "滚动体故障"}


class _ModelNotReady(Exception):
    """模型装载失败的内部信号：让页面把异常转成提示，而不是让程序崩掉。"""

    def __init__(self, cause: Exception) -> None:
        super().__init__(str(cause))
        self.cause = cause


# --------------------------------------------------------------------- 绘图工具

def _mpl_canvas():
    """延迟导入 matplotlib 的 Qt 画布，避免无显示环境下 import 就炸。

    同时把中文字体设好：matplotlib 默认 DejaVu Sans **不含中日韩字形**，
    实测会刷屏 "Glyph 5305 missing from font(s) DejaVu Sans"，
    图上的中文标题会变成方块。这里按可用性依次尝试常见中文字体。
    """

    import matplotlib
    from matplotlib import font_manager
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                 "WenQuanYi Zen Hei", "SimSun"):
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False   # 负号用 ASCII，避免同样缺字形

    fig = Figure(figsize=(6, 4))
    canvas = FigureCanvasQTAgg(fig)
    return canvas, fig


def plot_signals(fig, x: np.ndarray, fs: float, title: str = "时域波形") -> None:
    """时域 + FFT + 包络谱 三合一，供信号可视化页复用。"""

    fig.clear()
    ax1 = fig.add_subplot(3, 1, 1)
    n_show = min(x.size, 40_000)
    t = np.arange(n_show) / fs
    ax1.plot(t, x[:n_show], lw=0.6)
    ax1.set_xlabel("时间 (s)")
    ax1.set_ylabel("幅值 (g)")
    if len(title) > 28:
        title = f"{title[:17]}…{title[-10:]}"
    ax1.set_title(f"{title}\n前 {n_show} 点 · fs={fs:.0f} Hz")

    ax2 = fig.add_subplot(3, 1, 2)
    n = min(x.size, 1 << 16)
    X = np.abs(np.fft.rfft(x[:n] * np.hanning(n)))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    ax2.plot(f, X, lw=0.6)
    ax2.set_xlim(0, fs / 2)
    ax2.set_xlabel("频率 (Hz)")
    ax2.set_ylabel("幅值")
    ax2.set_title("FFT 频谱")

    ax3 = fig.add_subplot(3, 1, 3)
    env = envelope(x, fs, band=(0.0, 2000.0))
    Xe = np.abs(np.fft.rfft(env * np.hanning(env.size)))
    fe = np.fft.rfftfreq(env.size, 1.0 / fs)
    ax3.plot(fe, Xe, lw=0.6)
    ax3.set_xlim(0, 1000)
    ax3.set_xlabel("频率 (Hz)")
    ax3.set_ylabel("幅值")
    ax3.set_title("包络谱（Hilbert 解调，0~2 kHz 带通）")
    fig.set_layout_engine("constrained")



def plot_compare(fig, xa: np.ndarray, name_a: str, xb: np.ndarray, name_b: str,
                 fs: float = 12_000, title: str = "") -> None:
    """对比两个信号：时域叠加 / 频谱叠加 / **包络谱叠加**（诊断要点在这里）。

    为什么第三张图是包络谱而不是再次画频谱：轴承故障的判别依据在**低频包络**里
    （BPFO/BPFI/BSF 附近的调制），两张频谱叠在一起看不出故障差异，
    而包络谱叠加上去，"故障相对正常多出来的那些峰"一眼就能看到。

    两条曲线长度不同的处理：时域各画前 `n_show` 点；频谱与包络谱**各自独立算 FFT**
    再叠加（不做任何重采样或对齐），所以不存在"长度不一致"的问题。
    """

    fig.clear()

    ax1 = fig.add_subplot(3, 1, 1)
    n_show = min(xa.size, xb.size, 40_000)
    t = np.arange(n_show) / fs
    ax1.plot(t, xa[:n_show], lw=0.6, label=name_a, alpha=0.85)
    ax1.plot(t, xb[:n_show], lw=0.6, label=name_b, alpha=0.85)
    ax1.set_xlabel("时间 (s)")
    ax1.set_ylabel("幅值 (g)")
    ax1.set_title(f"时域对比（各取前 {n_show} 点，fs={fs:.0f} Hz）{title}")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(3, 1, 2)
    for sig, name in ((xa, name_a), (xb, name_b)):
        n = min(sig.size, 1 << 16)
        sp = np.abs(np.fft.rfft(sig[:n] * np.hanning(n)))
        ax2.plot(np.fft.rfftfreq(n, 1.0 / fs), sp, lw=0.6, label=name, alpha=0.85)
    ax2.set_xlim(0, fs / 2)
    ax2.set_xlabel("频率 (Hz)")
    ax2.set_ylabel("幅值")
    ax2.set_title("FFT 频谱对比")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(3, 1, 3)
    for sig, name in ((xa, name_a), (xb, name_b)):
        env = envelope(sig, fs, band=(0.0, 2000.0))
        se = np.abs(np.fft.rfft(env * np.hanning(env.size)))
        ax3.plot(np.fft.rfftfreq(env.size, 1.0 / fs), se, lw=0.6, label=name, alpha=0.85)
    ax3.set_xlim(0, 1000)
    ax3.set_xlabel("频率 (Hz)")
    ax3.set_ylabel("幅值")
    ax3.set_title("包络谱对比（故障判别要点：低频调制峰）")
    ax3.legend(fontsize=8)
    fig.set_layout_engine("constrained")



def plot_health(fig, hi: np.ndarray, warn_z: np.ndarray, rul_h: np.ndarray | None,
                levels: list[str] | None = None, fs_step_s: float = 10.0) -> None:
    """健康指标 + 预警通道 + RUL 曲线。"""

    fig.clear()
    t_h = np.arange(hi.size) * fs_step_s / 3600.0
    ax1 = fig.add_subplot(3, 1, 1)
    ax1.plot(t_h, hi, lw=0.8, label="RMS 健康指标")
    ax1.set_ylabel("HI (g)")
    ax1.set_title("健康指标（RMS）")
    ax1.legend(loc="upper left", fontsize=8)

    ax2 = fig.add_subplot(3, 1, 2, sharex=ax1)
    ax2.plot(t_h[: warn_z.size], warn_z[: t_h.size], lw=0.8, color="tab:red")
    for thr, name in ((3.0, "关注"), (10.0, "预警"), (15.0, "严重"), (20.0, "危急")):
        ax2.axhline(thr, ls="--", lw=0.6, color="gray")
        ax2.text(0, thr, name, fontsize=7, va="bottom")
    ax2.set_ylabel("基线 MAD-z")
    ax2.set_title("预警通道（基线 MAD-z + 滑动中值）")

    ax3 = fig.add_subplot(3, 1, 3, sharex=ax1)
    if rul_h is not None and np.isfinite(rul_h).any():
        ax3.plot(t_h[: rul_h.size], np.clip(rul_h[: t_h.size], 0, None), lw=0.8, color="tab:green")
        ax3.set_ylabel("RUL (h)")
        ax3.set_title("剩余寿命预测（平台期数值仅供参考）")
    else:
        ax3.text(0.5, 0.5, "数据不足，暂无 RUL 曲线", ha="center", va="center")
    ax3.set_xlabel("已运行时间 (h)")
    fig.tight_layout()


# --------------------------------------------------------------------- 拖放支持

def local_paths(mime, supported_only: bool = True) -> list[Path]:   # noqa: ANN001
    """从拖放数据里取出**本软件能用的**本地路径。

    两层过滤：
    1. 只接受本地文件（`isLocalFile()`）；拖进来的**网页链接、邮件附件、虚拟文件**
       会在 `toLocalFile()` 上返回空串，这类"看起来能拖但拿不到真实路径"的情况直接忽略；
    2. `supported_only=True` 时进一步只保留"能被本软件用起来"的项：
       振动数据文件（`.mat` / `.xls` / `.xlsx` / `.csv`），或**含这类文件的文件夹**，
       或**含 `acc_*.csv` 的轴承文件夹**。

    ★ 第 2 层是必须的：如果只做第 1 层，拖一个 `readme.txt` 进来也会被判为"可接收"
    （提示层亮起、鼠标显示可放置），**松开之后才告诉用户不支持** —— 这是体验缺陷，
    而不是功能缺陷，所以要在 `dragEnterEvent` 阶段就判断掉。
    """

    if not mime.hasUrls():
        return []
    out: list[Path] = []
    for url in mime.urls():
        if not url.isLocalFile():
            continue
        p = Path(url.toLocalFile())
        if not p.exists():
            continue
        if supported_only and not is_supported_drop(p):
            continue
        out.append(p)
    return out


_PRONOSTIA_RECORD_RE = re.compile(r"^(?:acc|temp)_\d+\.csv$", re.I)


def is_pronostia_record(p: Path) -> bool:
    """是否是 PRONOSTIA/FEMTO 的**逐文件记录**（`acc_00001.csv` / `temp_00001.csv`）。

    为什么要单独认它：`.csv` 现在也是诊断输入，若不排除，拖一个**数据根目录**
    （里面是 `Learning_set/Bearing1_1/acc_*.csv`）会被当成"批量诊断几万个文件"，
    每个都报一次"没有故障标签"。正确用法是拖**单个轴承文件夹**做寿命预测。
    """

    return bool(_PRONOSTIA_RECORD_RE.match(p.name))


def nested_bearing_dirs(d: Path) -> list[Path]:
    """`d` 之下（含自身直系）含 `acc_*.csv` 的目录，按路径排序去重。

    拖 `Full_Test_set` 这种**父目录**时，直接子目录才是真正的轴承，
    所以这里递归收集；上层会提示"共找到 N 个轴承，先载入第一个"。
    """

    return sorted({q.parent for q in d.rglob("acc_*.csv")})


def is_supported_drop(p: Path) -> bool:
    """单个路径是否是本软件能处理的内容。判据与 `classify_drop` 保持一致。"""

    sufs = diagnose_suffixes()
    if p.is_file():
        return p.suffix.lower() in sufs
    if p.is_dir():
        # 轴承文件夹（寿命预测，含父目录）或含振动数据的文件夹（批量诊断）
        if any(p.glob("acc_*.csv")):
            return True
        if nested_bearing_dirs(p):
            return True
        return next((q for q in p.rglob("*") if q.is_file()
                     and q.suffix.lower() in sufs
                     and not is_pronostia_record(q)), None) is not None
    return False


def describe_drop(paths: list[Path], max_names: int = 3) -> str:
    """给拖放提示层用的一句话预览：**松开前就能知道会导入什么**。

    初版提示层只有一句静态文案（"松开即可导入"），用户松手前其实不知道
    会导入几个文件、会不会把无关文件也带进来。这里在拖动阶段就把将要发生的事
    讲清楚 —— 拖放这种"一松手就生效"的操作，**可预期性比省一步更重要**。
    """

    mats, bearings, others = classify_drop(paths)
    parts: list[str] = []
    if mats:
        kinds = sorted({p.suffix.lower() for p in mats if p.suffix})
        # 单一格式时沿用“导入 N 个 .mat/.xls/.xlsx/.csv”的短文案；混合格式才展开说明。
        if len(kinds) == 1:
            label = f"{len(mats)} 个 {kinds[0]}"
        else:
            label = f"{len(mats)} 个振动数据文件（{'、'.join(kinds) or '振动数据'}）"
        if len(mats) == 1:
            parts.append(f"导入 {label}：{mats[0].name}")
        else:
            shown = "、".join(p.name for p in mats[:max_names])
            more = "" if len(mats) <= max_names else f" 等 {len(mats)} 个"
            parts.append(f"导入 {label}：{shown}{more}")
    if bearings:
        names = "、".join(p.name for p in bearings[:max_names])
        more = "" if len(bearings) <= max_names else f" 等 {len(bearings)} 个"
        parts.append(f"载入轴承文件夹：{names}{more}")
    if others:
        parts.append(f"将忽略 {len(others)} 个不支持的项目")
    return "；".join(parts) if parts else "松开即可导入"


def unsupported_drop_message(mime) -> str:                     # noqa: ANN001
    """拖入内容不被接受时，给用户一句**可操作**的说明，而不是静默无反应。

    常见情况：
      * 从 Excel/WPS/邮件窗口直接拖 → 只有虚拟文件，没有本地路径；
      * 图片/压缩包等根本不是诊断输入。
    """

    if not mime.hasUrls():
        return "拖入的内容不是本地文件；请从资源管理器拖入 .mat / .xls / .xlsx / .csv"

    local = [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile()]
    if not local:
        return ("没有取得本地文件路径：请从资源管理器拖入；"
                "从 Excel/WPS/邮件窗口直接拖通常只提供虚拟文件，软件读不到")

    sufs = {p.suffix.lower() for p in local}
    if ".txt" in sufs or ".tsv" in sufs:
        return ("纯文本 .txt 不能直接当振动数据：请把数据另存为 .csv"
                "（第一行列名，如 `Time (s),DE (g)`）后再拖入")
    names = "、".join(p.name for p in local[:3])
    return f"只支持 .mat / .xls / .xlsx / .csv 或含这些文件的文件夹；未导入：{names}"


def diagnose_suffixes() -> tuple[str, ...]:
    """可作为**诊断输入**的扩展名（单一来源）。

    为什么要收敛到一处：这个判断原来散落在 `is_supported_drop`、`local_paths`、
    `classify_drop`、拖放提示文案、文件选择过滤器**五处**。
    加一种格式就要改五处，漏一处就会出现"能拖但不能选"这类诡异现象。
    现在全部走常量 `SIGNAL_SUFFIXES`。
    """

    from ..config import SIGNAL_SUFFIXES

    return SIGNAL_SUFFIXES


def classify_drop(paths: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    """把拖入的路径分成三类：(诊断输入文件, PRONOSTIA 轴承文件夹, 其他)。

    判据只看结构，不看文件名是否"像"：
      * `.mat` / `.xls` / `.xlsx` / `.csv`（振动记录）→ 诊断输入；
      * 目录且含 `acc_*.csv` → 寿命预测输入（PRONOSTIA 形态）；
      * 目录下只有嵌套的轴承子目录（如 `Full_Test_set/Bearing1_1`）→ 同样归入寿命预测；
      * 其他目录 → 递归找诊断输入文件（批量诊断，排除 `acc_*.csv`）；找不到就当"其他"提示用户。
    """

    sufs = diagnose_suffixes()
    mats: list[Path] = []
    bearings: list[Path] = []
    others: list[Path] = []
    for p in paths:
        if p.is_file():
            (mats if p.suffix.lower() in sufs else others).append(p)
        elif p.is_dir():
            if any(p.glob("acc_*.csv")):
                bearings.append(p)
            else:
                # 父目录（如 `Full_Test_set`）：里面每个子目录才是轴承
                nested = nested_bearing_dirs(p)
                if nested:
                    bearings.extend(nested[:50])
                    continue
                # 递归找诊断输入，但**排除 PRONOSTIA 逐文件记录**（见 `is_pronostia_record`）
                found = sorted(q for q in p.rglob("*")
                               if q.is_file() and q.suffix.lower() in sufs
                               and not is_pronostia_record(q))
                if found:
                    mats.extend(found[:500])
                else:
                    others.append(p)
        else:
            others.append(p)
    return mats, bearings, others


class DropMixin:
    """给页面加"拖入文件即导入"的能力。

    用法：`class XxxPage(DropMixin, QWidget)`，并实现 `on_paths_dropped(paths)`。
    子控件（表格、文本框等）自己会吞掉拖放事件，所以在子控件上也装了同一个过滤器，
    否则**拖到表格上方反而没反应** —— 这是最容易漏的一处。
    """

    accept_drops = True
    drop_hint = "松开即可导入"

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:      # noqa: N802
        if getattr(self.window(), "_dragging_out", False):
            return
        paths = local_paths(event.mimeData()) if self.accept_drops else []
        if paths:
            event.acceptProposedAction()
            self._set_drop_active(True, self._hint_for(paths))
            return
        if event.mimeData().hasUrls():
            win = self.window()
            note = getattr(win, "note_unsupported_drop", None)
            if callable(note):
                note(event.mimeData())
            # 接受 DragEnter 才能收到 Drop，Drop 时再弹可操作说明；
            # 不显示蓝色“松开即可导入”提示层，避免给出错误的导入暗示。
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:      # noqa: N802
        self._set_drop_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:                # noqa: N802
        if getattr(self.window(), "_dragging_out", False):
            return
        self._set_drop_active(False)
        # 这里用 supported_only=False：能否处理已在 dragEnter 判过，
        # 此处取全部本地路径，交给 handle_dropped_paths 分流并报告"忽略了什么"。
        all_paths = local_paths(event.mimeData(), supported_only=False)
        supported = local_paths(event.mimeData())
        if supported:
            event.acceptProposedAction()
            self.on_paths_dropped(all_paths)
            return
        if event.mimeData().hasUrls():
            win = self.window()
            note = getattr(win, "note_unsupported_drop", None)
            if callable(note):
                note(event.mimeData(), show_box=True)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _hint_for(self, paths: list[Path]) -> str:
        """提示文案 = 本页的意图说明 + 这次拖入内容的具体预览。"""

        preview = describe_drop(paths)
        return f"{self.drop_hint}\n{preview}" if self.drop_hint else preview

    def _set_drop_active(self, active: bool, hint: str = "") -> None:
        win = self.window()
        if hasattr(win, "show_drop_hint"):
            win.show_drop_hint(active, hint or self.drop_hint)

    def on_paths_dropped(self, paths: list[Path]) -> None:         # pragma: no cover
        raise NotImplementedError

    def install_drop_filter_on_children(self) -> None:
        """让页面自己与所有子控件都能接收拖放事件。

        ★ 这一条是**用户实测反馈"拖进去没反应"**后才补上的：
        `DropMixin` 原来只实现了 `dragEnterEvent`/`dropEvent`，**没有调用
        `setAcceptDrops(True)`**，而 Qt 默认是关闭的 —— 于是页面自身
        （还有它上面的 `QTabWidget`）根本不接收拖放事件，链路在中间就断了。
        自检之所以全绿，是因为它直接调用 `page.dropEvent(...)`，
        **绕过了 Qt 的分发**，所以检测不到这个问题（见 `dropprobe` 的说明）。

        Qt 的规则：光标下最上层"接受拖放的控件"决定事件给谁。
        所以从 `QTabWidget` 到页面到子控件，整条链路都要打开，
        否则会不会生效取决于用户恰好拖到哪个控件上 —— 这正是最难查的一类问题。
        """

        self.setAcceptDrops(True)          # 关键：页面自身必须打开
        for child in self.findChildren(QWidget):
            child.installEventFilter(self)
            # 表格/列表的 viewport 会按 QAbstractItemView 的 dragDropMode 自己处理
            # 拖放（诊断结果表是 DragOnly），从而把文件拖放吞掉。让它们不接收
            # drop，事件就会上浮到页面（页面已 setAcceptDrops(True)），由统一
            # 逻辑处理；拖出（dragEnabled）不受影响。
            if (isinstance(child, QAbstractItemView)
                    or isinstance(child.parentWidget(), QAbstractItemView)):
                child.setAcceptDrops(False)
            else:
                child.setAcceptDrops(True)

    def eventFilter(self, obj, event) -> bool:                     # noqa: N802, ANN001
        if getattr(self.window(), "_dragging_out", False):
            return False
        et = event.type()
        if et == QEvent.DragEnter:
            if self.accept_drops:
                paths = local_paths(event.mimeData())
                if paths:
                    event.acceptProposedAction()
                    self._set_drop_active(True, self._hint_for(paths))
                    return True
                if event.mimeData().hasUrls():
                    win = self.window()
                    note = getattr(win, "note_unsupported_drop", None)
                    if callable(note):
                        note(event.mimeData())
                    event.acceptProposedAction()
                    return True
        elif et == QEvent.DragLeave:
            self._set_drop_active(False)
        elif et == QEvent.Drop:
            all_paths = local_paths(event.mimeData(), supported_only=False)
            supported = local_paths(event.mimeData())
            if supported:
                event.acceptProposedAction()
                self._set_drop_active(False)
                self.on_paths_dropped(all_paths)
                return True
            if event.mimeData().hasUrls():
                win = self.window()
                note = getattr(win, "note_unsupported_drop", None)
                if callable(note):
                    note(event.mimeData(), show_box=True)
                event.acceptProposedAction()
                return True
        return super().eventFilter(obj, event)


class DropForwarder(QObject):
    """把“拖到不支持拖放的页面/子控件”上的文件转发给主窗口。

    为什么需要：数据/信号/诊断/寿命四页用 `DropMixin`；历史/模型/报告三页不是。
    这三页上的 `QPlainTextEdit` / `QTableWidget` 默认自己接收拖放，文件拖上去
    会被控件吞掉，主窗口收不到，用户看到的就是“拖进去没反应”。这里在页面与
    所有子控件上装同一个过滤器，把文件拖放统一转给 `handle_dropped_paths()`。
    """

    def __init__(self, win: "MainWindow") -> None:
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, event) -> bool:                     # noqa: N802, ANN001
        if getattr(self.win, "_dragging_out", False):
            return False
        et = event.type()
        md = getattr(event, "mimeData", lambda: None)()
        if et == QEvent.DragEnter:
            if md is not None and md.hasUrls():
                paths = local_paths(md)
                if paths:
                    event.acceptProposedAction()
                    self.win.show_drop_hint(True, describe_drop(paths))
                else:
                    self.win.note_unsupported_drop(md)
                    # 接受 DragEnter 才会收到 Drop；Drop 时再弹一次可操作的说明。
                    # 否则控件（QTextBrowser/QPlainTextEdit）会把事件吞掉，
                    # 用户看到的就是“拖进去完全没反应”。
                    event.acceptProposedAction()
                return True
        elif et == QEvent.DragLeave:
            self.win.show_drop_hint(False)
        elif et == QEvent.Drop:
            if md is not None and md.hasUrls():
                paths = local_paths(md, supported_only=False)
                supported = local_paths(md)
                self.win.show_drop_hint(False)
                event.acceptProposedAction()
                if supported:
                    self.win.handle_dropped_paths(paths, page=self.win.tabs.currentWidget())
                else:
                    self.win.note_unsupported_drop(md, show_box=True)
                return True
        return False


class WindowDropRouter(QObject):
    """应用级文件拖放路由：在事件到达表格/文本框之前接管。

    为什么页面级过滤器不够：数据页、诊断页的主体是 `QTableWidget`。真实拖放时
    事件落在表格的 viewport 上，而 `QAbstractItemView` 会按自己的 `dragDropMode`
    先做判断（诊断结果表是 `DragOnly`），页面过滤器只在某些路径上被调用，
    表现就是“有的页能拖、有的页完全没反应”。装在 `QApplication` 上后，
    所有落点都先经过这里，不再依赖具体子控件的拖放策略。
    """

    def __init__(self, win: "MainWindow") -> None:
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, event) -> bool:                     # noqa: N802, ANN001
        # 结果表“拖出导出”时，拖拽起点也在本窗口内；不能把它当成文件导入。
        if getattr(self.win, "_dragging_out", False):
            return False
        et = event.type()
        if et not in (QEvent.DragEnter, QEvent.DragMove,
                      QEvent.DragLeave, QEvent.Drop):
            return False
        if not isinstance(obj, QWidget) or obj.window() is not self.win:
            return False
        md = getattr(event, "mimeData", lambda: None)()
        if md is None or not md.hasUrls():
            return False

        if et in (QEvent.DragEnter, QEvent.DragMove):
            if et == QEvent.DragEnter:
                paths = local_paths(md)
                if paths:
                    self.win.show_drop_hint(True, describe_drop(paths))
                else:
                    self.win.show_drop_hint(False)
                    self.win.note_unsupported_drop(md)
            # DragMove 也要接受，否则表格 viewport 会在移动阶段把拖拽判死，
            # 后面根本收不到 Drop。
            event.acceptProposedAction()
            return True

        if et == QEvent.DragLeave:
            self.win.show_drop_hint(False)
            return False

        # Drop
        all_paths = local_paths(md, supported_only=False)
        supported = local_paths(md)
        self.win.show_drop_hint(False)
        event.acceptProposedAction()
        if supported:
            self.win.handle_dropped_paths(all_paths, page=self.win.tabs.currentWidget())
        else:
            self.win.note_unsupported_drop(md, show_box=True)
        return True


class ResultsTableWidget(QTableWidget):
    """诊断结果表：支持**把结果拖出去**（拖到资源管理器或 Excel 即导出）。

    为什么加这个：诊断完一批数据后，用户最常做的下一步是"把结果拿出来"。
    原来的路径是「导出诊断结果 CSV」→ 弹保存对话框 → 选目录 → 命名，
    四步操作。拖出去只要一步，而且**拖到 Excel 窗口里会直接变成表格**。

    实现要点：
      * 拖出的是**临时文件**（`拖出导出_<时间戳>.csv`），会记在
        `MainWindow._dragged_files` 里，退出时统一清理 —— 否则用户的临时目录
        会被这些一次性文件堆满。
      * MIME 同时设置 `text/uri-list`（给资源管理器）与 `text/plain`（给记事本等），
        格式不上锁，拖到哪都能用。
    """

    def __init__(self, rows: int, cols: int) -> None:
        super().__init__(rows, cols)
        self.setDragEnabled(True)
        self.setDragDropMode(QTableWidget.DragOnly)
        self.drag_start_pos = None

    # -- 起拖判定
    def mousePressEvent(self, event) -> None:                  # noqa: N802, ANN001
        if event.button() == Qt.LeftButton:
            self.drag_start_pos = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:                   # noqa: N802, ANN001
        if not (event.buttons() & Qt.LeftButton) or self.drag_start_pos is None:
            return
        # Qt 的默认起拖距离判定：超过系统阈值才算拖，避免误触
        if (event.pos() - self.drag_start_pos).manhattanLength() < QApplication.startDragDistance():
            return
        self._start_drag()

    def _start_drag(self) -> None:
        from PyQt5.QtCore import QMimeData, QUrl
        from PyQt5.QtGui import QDrag

        win = self.window()
        maker = getattr(win, "make_drag_out_file", None)
        if maker is None:
            return
        path = maker(self)
        if path is None:
            return
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        mime.setText(str(path))
        drag = QDrag(self)
        drag.setMimeData(mime)
        win._dragging_out = True
        try:
            drag.exec_(Qt.CopyAction)
        finally:
            win._dragging_out = False


class DropOverlay(QWidget):
    """拖拽时覆盖在窗口上的提示层（半透明底 + 虚线框）。

    单独做一个浮层而不是改各处控件的样式，是因为"拖到哪个子控件上都该有反馈"
    是全局行为；用浮层只需要在一处维护。
    `WA_TransparentForMouseEvents` 必须开，否则浮层自己会吃掉拖放事件。
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.hint = ""
        self.hide()

    def set_hint(self, text: str) -> None:
        self.hint = text
        self.update()

    def paintEvent(self, event) -> None:                       # noqa: N802, ANN001
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(30, 90, 160, 60))

        pen = painter.pen()
        pen.setColor(QColor(30, 90, 160, 220))
        pen.setWidth(3)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.drawRect(self.rect().adjusted(6, 6, -7, -7))

        text = self.hint or "松开即可导入"
        font = painter.font()
        font.setPointSize(max(13, font.pointSize() + 4))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(20, 60, 120))
        # 居中画在浮层中部，带底色条，保证在深色页面上也看得清
        metrics = painter.fontMetrics()
        w = min(metrics.horizontalAdvance(text) + 40, self.width() - 40)
        h = metrics.height() + 24
        box = QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)
        painter.fillRect(box, QColor(255, 255, 255, 235))
        painter.setPen(QColor(20, 60, 120))
        painter.drawText(box, Qt.AlignCenter, text)


# --------------------------------------------------------------------- 页签

class DataPage(DropMixin, QWidget):
    """数据管理：导入 .mat / 选择轴承文件夹，展示元数据。"""

    drop_hint = "松开：导入振动数据（.mat / .xls / .xlsx / .csv），或含 acc_*.csv 的轴承文件夹"

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        # ★ 小白引导：说明"要准备什么、点了会发生什么"。
        #   原来这一页第一个控件就是「选择 PRONOSTIA 轴承文件夹…」，
        #   对不懂数据集的人完全是天书。
        lead = QFrame()
        lead.setObjectName("introCard")
        lead_lay = QVBoxLayout(lead)
        lead_lay.setContentsMargins(18, 16, 18, 16)
        lead_lay.setSpacing(6)
        t = QLabel("第一步：把振动数据文件拖进来")
        t.setObjectName("introTitle")
        b = QLabel(
            "支持的格式：<b>.mat</b>（MATLAB 数据）、<b>.xls / .xlsx</b>（Excel）或 <b>.csv</b>（逗号/分号/制表符分隔），"
            "缺少采样率或转速时可手动填写。"
            "<br>直接把文件或整个文件夹拖到本页即可导入，文件会出现在下面的列表里。"
            "看波形去「② 查看波形」，出结论去「③ 诊断结论」。"
            "<br><span style='color:#526360'>不知道去哪找文件？点下面的按钮也一样。"
            "数据必须来自<b>驱动端（DE）</b>加速度计。</span>")
        b.setObjectName("introText")
        b.setWordWrap(True)
        lead_lay.addWidget(t)
        lead_lay.addWidget(b)
        lay.addWidget(lead)

        self.btn_mat = QPushButton("导入振动数据…")
        self.btn_mat.setProperty("primary", True)
        self.btn_mat.setMinimumWidth(156)
        self.btn_dir = QPushButton("导入文件夹…")
        self.btn_pron = QPushButton("选择 PRONOSTIA 轴承文件夹…")
        for b in (self.btn_mat, self.btn_dir, self.btn_pron):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["来源", "采样点数", "转速 (rpm)", "载荷档", "类型"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        lay.addWidget(self.table)
        self._empty_placeholder = False
        self._show_empty_placeholder()
        self.info = QLabel("尚未导入数据。支持 CWRU `.mat`（自动识别 `X###_DE_time` / `DE_time` 变量名）、"
                           "`.xls` / `.xlsx` / `.csv` 振动记录与 PRONOSTIA 轴承文件夹（`acc_*.csv`）。"
                           "振动记录缺少采样率或转速时，导入时可手动填写。")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        self.btn_mat.clicked.connect(self.import_mat)
        self.btn_dir.clicked.connect(self.import_dir)
        self.btn_pron.clicked.connect(self.import_pronostia)

    # -- 导入逻辑
    def _show_empty_placeholder(self) -> None:
        """空表时给出明确的下一步，避免一大片白色区域看起来像加载失败。"""

        self.table.clearSpans()
        self.table.setRowCount(1)
        item = QTableWidgetItem(
            "尚未导入振动数据\n拖入 .mat / .xls / .xlsx / .csv 文件，或使用上方按钮选择\n"
            "导入后会在这里看到文件、转速与载荷")
        item.setTextAlignment(Qt.AlignCenter)
        item.setFlags(Qt.NoItemFlags)
        item.setForeground(QColor("#7b8b86"))
        self.table.setItem(0, 0, item)
        self.table.setSpan(0, 0, 1, self.table.columnCount())
        self.table.setRowHeight(0, 180)
        self._empty_placeholder = True

    def show_imported(self, paths: list[Path]) -> int:
        """把拖入/选入的文件导入本页：填充文件表与下拉框，**不自动跳页**。

        2026-10-21 按用户反馈调整：以前拖进数据页会自动诊断并跳到「③ 诊断结论」，
        用户以为“没导入成功、只是跳走了”。现在数据页只负责导入与元数据展示，
        要看波形去 ②，要结论去 ③。
        """

        from ..data.excel_io import NeedSamplingRate
        from ..data.inventory import load_from_rpm

        imported = []
        fs_overrides = {}
        rpm_choices = {}
        rows = []
        for p in paths:
            kind = {".xls": "Excel（DE 通道）", ".xlsx": "Excel（DE 通道）",
                    ".csv": "CSV（DE 通道）"}.get(
                p.suffix.lower(), "CWRU 驱动端")
            try:
                try:
                    x, rpm, _key = self.win.diag.read_mat(p)
                    missing_fs = (self.win.diag.last_fs_info() or {}).get("fs_declared") is None
                except NeedSamplingRate:
                    missing_fs = True
                if missing_fs:
                    fs = self._ask_sampling_rate(p)
                    if fs is None:
                        continue
                    x, rpm, _key = self.win.diag.read_mat(p, fs_override=fs)
                    fs_overrides[p] = fs
            except Exception as exc:                       # noqa: BLE001
                imported.append(p)
                rows.append((p.name, 0, None, None, f"读取失败 {type(exc).__name__}"))
                continue
            if rpm is None or not isfinite(rpm) or rpm <= 0:
                rpm = self._ask_rpm(p)
                if rpm is None:
                    continue
                rpm_choices[p] = rpm
            imported.append(p)
            rows.append((p.name, int(x.size), rpm, load_from_rpm(rpm), kind))

        if imported or not paths:
            self.win.set_mat_files(imported, rpm_choices=rpm_choices, fs_overrides=fs_overrides)
            self.table.clearSpans()
            self._empty_placeholder = False
            self.table.setRowCount(0)
            for row in rows:
                self._add_row(*row)
        skipped = len(paths) - len(imported)
        skipped_text = f"已跳过 {skipped} 个未填写采样率或转速的文件。" if skipped else ""
        self.info.setText(
            f"本次导入 {len(imported)} 个振动数据文件。{skipped_text}"
            "到「② 查看波形」看波形，或到「③ 诊断结论」出结论。")
        return len(imported)

    def _ask_sampling_rate(self, path: Path) -> float | None:
        label = f"「{path.name}」缺少可用采样率。请填写实际采样率（Hz）。\n取消将跳过此文件。"
        while True:
            text, ok = QInputDialog.getText(self, "请输入采样率", label)
            if not ok:
                return None
            try:
                fs = float(text)
            except ValueError:
                fs = 0
            if 100 <= fs <= 500_000:
                return fs
            label = f"「{path.name}」的采样率须在 100–500000 Hz 之间。\n取消将跳过此文件。"

    def _ask_rpm(self, path: Path) -> float | None:
        label = f"「{path.name}」缺少可用转速。请填写实际转速（rpm）。\n取消将跳过此文件。"
        while True:
            text, ok = QInputDialog.getText(self, "请输入转速", label)
            if not ok:
                return None
            try:
                rpm = float(text)
            except ValueError:
                rpm = 0
            if isfinite(rpm) and rpm > 0:
                return rpm
            label = f"「{path.name}」的转速必须是大于 0 的数值（rpm）。\n取消将跳过此文件。"

    def _add_row(self, source: str, n: int, rpm, load, kind: str) -> None:
        if getattr(self, "_empty_placeholder", False):
            self.table.clearSpans()
            self.table.setRowCount(0)
            self._empty_placeholder = False
        r = self.table.rowCount()
        self.table.insertRow(r)
        cells = [source, str(n), ("—" if rpm is None else f"{rpm:g}"),
                 ("—" if load is None else f"{load} HP"), kind]
        for c, text in enumerate(cells):
            self.table.setItem(r, c, QTableWidgetItem(text))

    def import_mat(self) -> None:
        from ..config import SIGNAL_FILTER

        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择振动数据文件（.mat / .xls / .xlsx / .csv）", "", SIGNAL_FILTER)
        if not paths:
            return
        self.show_imported([Path(p) for p in paths])

    def import_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择含振动数据的文件夹")
        if not d:
            return
        sufs = diagnose_suffixes()
        paths = sorted(p for p in Path(d).rglob("*")
                       if p.is_file() and p.suffix.lower() in sufs)
        self.show_imported(paths)

    def import_pronostia(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择 PRONOSTIA 轴承文件夹（含 acc_*.csv）")
        if not d:
            return
        self.win.set_pronostia_dir(Path(d))
        n = len(list(Path(d).glob("acc_*.csv")))
        self._add_row(Path(d).name, n, None, None, "PRONOSTIA 全寿命")
        self.info.setText(f"已载入轴承 {Path(d).name}：{n} 个 acc 文件。"
                          "到「寿命预测」计算健康指标与 RUL。")

    # -- 拖放落点
    def on_paths_dropped(self, paths: list[Path]) -> None:
        self.win.handle_dropped_paths(paths, page=self)


class SignalPage(DropMixin, QWidget):
    """信号可视化 + 一键特征计算（D19：特征计算并入本页）。"""

    drop_hint = "松开：导入并绘制该文件"

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.setMinimumWidth(220)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.btn_plot = QPushButton("绘制波形")
        self.btn_plot.setProperty("primary", True)
        self.btn_batch_plot = QPushButton("批量出图（存到 reports/figures）")
        self.btn_feat = QPushButton("一键计算特征")
        self.btn_expand_plot = QPushButton("独立波形窗口")
        for w in (QLabel("文件："), self.combo, self.btn_plot, self.btn_expand_plot,
                  self.btn_batch_plot, self.btn_feat):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)

        # 对比行：选第二个文件 → 三图叠加（时域 / 频谱 / **包络谱**）
        row2 = QHBoxLayout()
        self.combo_b = QComboBox()
        self.combo_b.setMinimumWidth(220)
        self.combo_b.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.btn_compare = QPushButton("对比两条曲线")
        self.btn_compare.setToolTip("叠加显示：时域、FFT 频谱、包络谱。"
                                    "轴承故障的判别要点在包络谱的低频调制峰上。")
        row2.addWidget(QLabel("对比基准："))
        row2.addWidget(self.combo_b)
        row2.addWidget(self.btn_compare)
        row2.addWidget(QLabel("（先导入两条以上记录，再选基准文件）"))
        row2.addStretch(1)
        lay.addLayout(row2)

        split = QSplitter(Qt.Vertical)
        self.canvas, self.fig = _mpl_canvas()
        self.canvas.setMinimumHeight(330)
        plot_panel = QWidget()
        self._plot_layout = QVBoxLayout(plot_panel)
        self._plot_layout.setContentsMargins(0, 0, 0, 0)
        self._plot_layout.addWidget(self.canvas)
        split.addWidget(plot_panel)
        self.feat_text = QPlainTextEdit()
        self.feat_text.setReadOnly(True)
        self.feat_text.setMinimumHeight(84)
        self.feat_text.setMaximumHeight(170)
        self.feat_text.setPlaceholderText("点「一键计算特征」在这里显示时域/频域特征值，"
                                          "并可保存为特征库 CSV。")
        split.addWidget(self.feat_text)
        split.setCollapsible(0, False)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([620, 100])
        lay.addWidget(split, 1)

        self._plot_window = QDialog(self, Qt.Window | Qt.WindowCloseButtonHint
                                    | Qt.WindowMinMaxButtonsHint)
        self._plot_window.setWindowTitle("波形与频谱")
        self._plot_window.setMinimumWidth(600)
        self._plot_window.setSizeGripEnabled(True)
        self._plot_window.setLayout(QVBoxLayout())
        self._plot_window.finished.connect(self._restore_plot)
        self.btn_expand_plot.clicked.connect(self._show_plot_window)
        self.btn_plot.clicked.connect(self.plot_current)
        self.btn_batch_plot.clicked.connect(self.batch_plot)
        self.btn_feat.clicked.connect(self.compute_features)
        self.btn_compare.clicked.connect(self.compare_with)
        self.win.signal_changed.connect(self.refresh)

    def _show_plot_window(self) -> None:
        if not self._plot_window.isVisible():
            self._plot_window.layout().addWidget(self.canvas)
            screen = self.screen().availableGeometry()
            self._plot_window.resize(min(1100, screen.width()), min(760, screen.height() - 48))
            self._plot_window.show()
        self._plot_window.raise_()
        self._plot_window.activateWindow()

    def _restore_plot(self) -> None:
        self._plot_layout.addWidget(self.canvas)
        self.canvas.show()

    def refresh(self) -> None:
        for combo in (self.combo, self.combo_b):
            keep = combo.currentData()
            combo.clear()
            for p in self.win.mat_files:
                combo.addItem(p.name, str(p))
            if keep is not None:
                idx = combo.findData(keep)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        # 默认把"对比基准"设成第二条，省一次点击（常见用法就是拿正常基线当基准）
        if self.combo_b.count() >= 2 and self.combo_b.currentIndex() == 0:
            self.combo_b.setCurrentIndex(1)

    def compare_with(self) -> None:
        """把当前文件与对比基准叠在一起画。"""

        if self.combo.count() == 0 or self.combo_b.count() == 0:
            QMessageBox.information(self, "提示", "请先导入至少两条振动数据记录，再选择对比基准。")
            return
        data_a = self.combo.currentData()
        data_b = self.combo_b.currentData()
        # 至少两条记录才有"对比"可言：只有一个文件时 currentData() 会是 None，
        # 直接 Path(None) 会抛 TypeError —— 空选择必须提示，不能崩。
        if not data_a or not data_b:
            QMessageBox.information(
                self, "还差一条记录",
                "对比需要**两条**记录（例如一条正常基线 + 一条待判数据）。\n\n"
                "请先到「数据管理」导入两条以上 .mat（可一次多选，或直接把文件拖进窗口），\n"
                f"当前已导入 {len(self.win.mat_files)} 条。")
            return
        path_a = Path(data_a)
        path_b = Path(data_b)
        if path_a == path_b:
            QMessageBox.information(self, "提示",
                                    "当前文件与对比基准是同一个文件。\n"
                                    "请在「数据管理」导入两条以上记录，然后选一个不同的基准。")
            return
        try:
            xa, rpm_a, _ = self.win.diag.read_mat(path_a, fs_override=self.win._fs_overrides.get(path_a))
            xb, rpm_b, _ = self.win.diag.read_mat(path_b, fs_override=self.win._fs_overrides.get(path_b))
            rpm_a = self.win._rpm_choices.get(path_a, rpm_a)
            rpm_b = self.win._rpm_choices.get(path_b, rpm_b)
        except Exception as exc:                                   # noqa: BLE001
            QMessageBox.critical(self, "读取失败", f"{type(exc).__name__}: {exc}")
            return

        try:
            plot_compare(self.fig, xa, path_a.name, xb, path_b.name, FS_DEFAULT)
            self.canvas.draw()
        except Exception as exc:                               # noqa: BLE001
            self.fig.clear()
            self.canvas.draw()
            QMessageBox.information(
                self, "无法对比",
                f"其中一份数据点数太少，无法做包络对比\n\n"
                f"{type(exc).__name__}: {exc}")
            return

        lines = [f"对比：{path_a.name}（转速 {rpm_a if rpm_a else '—'}）"
                 f"  vs  {path_b.name}（转速 {rpm_b if rpm_b else '—'}）", "",
                 "怎么看这张图：",
                 "  · 第 3 张包络谱是关键 —— 轴承故障会在 BPFO/BPFI/BSF 附近出现调制峰；",
                 "  · 两条曲线在同一频率上「只有一条有峰」，才是可用的判别依据；",
                 "  · 若某个峰两条都有（如 71.9 Hz 这种试验台共模成分），不能当故障判据。",
                 "",
                 "定量参考（RMS / 峰值 / 峭度）："]
        for sig, name in ((xa, path_a.name), (xb, path_b.name)):
            rms = float(np.sqrt(np.mean(sig ** 2)))
            peak = float(np.abs(sig).max())
            mu = float(sig.mean())
            sd = float(sig.std())
            kurt = float(np.mean(((sig - mu) / (sd if sd > 1e-12 else 1.0)) ** 4) - 3.0)
            lines.append(f"  {name:28s} RMS={rms:.4f} g  峰值={peak:.4f} g  峭度={kurt:.3f}")
        self.feat_text.setPlainText("\n".join(lines))

    def _current_signal(self):
        if self.combo.count() == 0:
            QMessageBox.information(self, "提示", "请先在「数据管理」页导入振动数据文件（.mat/.xls/.xlsx/.csv）。")
            return None
        p = Path(self.combo.currentData())
        try:
            diag = self.win.diag          # 可能抛（缺模型 / 缺依赖）
        except Exception as exc:          # noqa: BLE001
            self.win._model_error(exc)
            return None
        try:
            x, rpm, key = diag.read_mat(p, fs_override=self.win._fs_overrides.get(p))
        except Exception as exc:          # noqa: BLE001
            QMessageBox.critical(self, "读取失败", f"{p.name}\n\n{type(exc).__name__}: {exc}")
            return None
        return x, self.win._rpm_choices.get(p, rpm), key

    def plot_current(self) -> None:
        got = self._current_signal()
        if got is None:
            return
        x, rpm, key = got
        # ★ 短信号会让包络滤波报错（filtfilt 需 > padlen 点）。
        #   这个槽函数原来没有 try/except，异常会直接进 Qt 事件循环
        #   （PyQt5 >= 5.5 默认 qFatal）—— 实测 10 点的 「绘制波形」就会崩。
        try:
            plot_signals(self.fig, x, FS_DEFAULT, title=f"{self.combo.currentText()} [{key}]")
            self.canvas.draw()
        except Exception as exc:                               # noqa: BLE001
            self.fig.clear()
            self.canvas.draw()
            QMessageBox.information(
                self, "无法绘图",
                f"数据不足以绘制完整图表（包络谱需要更多点）\n\n"
                f"{type(exc).__name__}: {exc}")
        if rpm is not None:
            cf = characteristic_frequencies(float(rpm))
            self.feat_text.setPlainText(
                f"转速 {rpm:g} rpm ⇒ 转频 fr={cf['fr']:.2f} Hz，"
                f"BPFO={cf['BPFO']:.2f} Hz，BPFI={cf['BPFI']:.2f} Hz，"
                f"BSF={cf['BSF']:.2f} Hz，FTF={cf['FTF']:.2f} Hz\n"
                "（这些频率仅供参考：报告 §C2 实测 71.9 Hz 在四种状态下均存在，"
                "属试验台共模成分，不能单凭谱峰判故障）")

    def batch_plot(self) -> None:
        if not self.win.mat_files:
            QMessageBox.information(self, "提示", "请先导入振动数据文件（.mat/.xls/.xlsx/.csv）。")
            return
        outdir = Path("reports") / "figures"
        outdir.mkdir(parents=True, exist_ok=True)
        done = 0
        for p in self.win.mat_files:
            try:
                x, _rpm, _key = self.win.diag.read_mat(p, fs_override=self.win._fs_overrides.get(p))
                plot_signals(self.fig, x, FS_DEFAULT, title=p.name)
                self.fig.savefig(outdir / f"{p.stem}_signals.png", dpi=110)
                done += 1
                QApplication.processEvents()
            except Exception:                              # noqa: BLE001
                continue
        self.canvas.draw()
        QMessageBox.information(self, "完成", f"已生成 {done} 张图到 {outdir.resolve()}")

    def compute_features(self) -> None:
        got = self._current_signal()
        if got is None:
            return
        x, rpm, _key = got
        from ..features import FEATURE_NAMES, build_features

        # ★ 必须先检查点数（B08）：
        #   原来写 `max(int(x.size // WINDOW), 1)` —— 对 2048 点的合法文件，
        #   窗口数被强制抬到 1，再 reshape 成 (1, 1, 4096) 直接
        #   ValueError；而这个槽函数没有捕获异常，用户点一下就报错。
        n_win = int(x.size // WINDOW)
        if n_win < 1:
            QMessageBox.information(
                self, "数据不足",
                f"当前信号只有 {int(x.size)} 点，不足一个分析窗口（{WINDOW} 点）。\n\n"
                f"特征计算需要至少 {WINDOW} 点数据，请换用更长的记录。")
            return
        win = x[: n_win * WINDOW].reshape(n_win, 1, WINDOW)
        f = build_features(win)
        mean = f.mean(axis=0)
        lines = [f"窗口数 {n_win}（窗长 {WINDOW} 点）", "", "特征（窗口均值）："]
        lines += [f"  {name:20s} {v: .6g}" for name, v in zip(FEATURE_NAMES, mean)]
        csv_path = Path("reports") / f"features_{Path(self.combo.currentData()).stem}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(FEATURE_NAMES)
            w.writerows(f.tolist())
        lines += ["", f"已保存逐窗口特征库：{csv_path.resolve()}（{n_win} 行）"]
        self.feat_text.setPlainText("\n".join(lines))

    # -- 拖放落点
    def on_paths_dropped(self, paths: list[Path]) -> None:
        self.win.handle_dropped_paths(paths, page=self)


class VerdictCard(QFrame):
    """结论卡片：把一条诊断结果翻译成大白话。

    设计目标：**不懂振动分析的人也能一眼看懂"有没有事、要不要管"**。
    颜色与图标只是辅助，结论本身完全来自模型（见 plain.verdict_verdict）。
    """

    _COLORS = {
        "ok": ("#e8f5e9", "#2e7d32", "#1b5e20"),
        "warn": ("#fff8e1", "#ef6c00", "#e65100"),
        "bad": ("#ffebee", "#c62828", "#b71c1c"),
        "unknown": ("#eceff1", "#546e7a", "#37474f"),
        "idle": ("#f5f5f5", "#9e9e9e", "#757575"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumHeight(120)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(6)

        self.icon = QLabel("👋")
        self.icon.setStyleSheet("font-size: 32px;")
        self.headline = QLabel("还没有诊断结果")
        self.headline.setWordWrap(True)
        self.sub = QLabel("把 .mat / .xls / .xlsx / .csv 文件拖到窗口里，会自动诊断并在这里显示结论。")
        self.sub.setWordWrap(True)
        self.sub.setStyleSheet("font-size: 15px;")
        self.advice = QLabel("")
        self.advice.setWordWrap(True)
        self.advice.setStyleSheet("font-size: 15px;")
        self.badge = QLabel("")
        self.badge.setWordWrap(True)

        top = QHBoxLayout()
        top.setSpacing(14)
        top.addWidget(self.icon, 0)
        col = QVBoxLayout()
        col.setSpacing(3)
        col.addWidget(self.headline)
        col.addWidget(self.sub)
        top.addLayout(col, 1)
        lay.addLayout(top)
        lay.addWidget(self.badge)
        lay.addWidget(self.advice)
        self._apply("idle")

    def _apply(self, level: str) -> None:
        bg, border, fg = self._COLORS.get(level, self._COLORS["idle"])
        self.setStyleSheet(
            f"VerdictCard {{ background-color: {bg}; border: 1px solid {border};"
            f" border-radius: 8px; }}")
        self.headline.setStyleSheet(f"font-size: 22px; font-weight: 700; color: {fg};")
        self.badge.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {fg};")

    def show_result(self, res) -> None:
        from .plain import verdict_verdict

        info = verdict_verdict(res)
        self.icon.setText(info["icon"])
        self.headline.setText(info["headline"])
        self.sub.setText(info["sub"])
        self.badge.setText(info.get("confidence", ""))
        self.advice.setText("→ " + info["advice"] if info["advice"] else "")
        self._apply(info["level"])

    def show_idle(self, text: str | None = None) -> None:
        self.icon.setText("👋")
        self.headline.setText("还没有诊断结果")
        self.sub.setText(text or "把 .mat / .xls / .xlsx / .csv 文件拖到窗口里，会自动诊断并在这里显示结论。")
        self.badge.setText("")
        self.advice.setText("")
        self._apply("idle")

    def show_multi(self, results) -> None:
        """批量诊断给一句汇总，而不是只显示最后一条。"""

        from .plain import verdict_verdict

        n = len(results)
        if n == 0:
            self.show_idle()
            return
        if n == 1:
            self.show_result(results[0])
            return
        infos = [verdict_verdict(r) for r in results]
        counts: dict[str, int] = {}
        for i in infos:
            counts[i["level"]] = counts.get(i["level"], 0) + 1
        ok, warn = counts.get("ok", 0), counts.get("warn", 0)
        bad, unk = counts.get("bad", 0), counts.get("unknown", 0)
        parts = []
        if ok:
            parts.append(f"{ok} 个正常")
        if warn:
            parts.append(f"{warn} 个轻微/中等故障")
        if bad:
            parts.append(f"{bad} 个较重故障")
        if unk:
            parts.append(f"{unk} 个无结论")
        level = "bad" if bad else ("warn" if warn else ("ok" if ok else "unknown"))
        self.icon.setText({"bad": "⛔", "warn": "⚠️",
                           "ok": "✅", "unknown": "❓"}[level])
        self.headline.setText(f"共诊断 {n} 个文件：" + "，".join(parts))
        worst = [r for r, i in zip(results, infos) if i["level"] == "bad"]
        if worst:
            self.sub.setText(f"最需要关注的是「{worst[0].source}」。")
            self.advice.setText("→ 建议先处理这一类，再复查其余文件。")
        elif warn:
            self.sub.setText("有故障特征但程度不重。")
            self.advice.setText("→ 到「④ 历史汇总」可以按结论筛选、导出汇总表。")
        else:
            self.sub.setText("这一批都没发现问题。")
            self.advice.setText("→ 可以在「⑥ 导出报告」一键生成正式报告。")
        self.badge.setText("")
        self._apply(level)


class DiagnosisPage(DropMixin, QWidget):
    """故障诊断：单条与批量。"""

    drop_hint = "松开：导入并立即诊断"

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.combo = QComboBox()
        self.combo.setMinimumWidth(300)
        self.btn_one = QPushButton("诊断当前文件")
        self.btn_one.setProperty("primary", True)
        self.btn_all = QPushButton("批量诊断全部")
        self.btn_export = QPushButton("导出诊断结果 CSV")
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setProperty("danger", True)
        self.btn_cancel.setVisible(False)
        for w in (QLabel("文件："), self.combo, self.btn_one, self.btn_all,
                  self.btn_export, self.btn_cancel):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)

        # ① 结论卡片：小白先看这一块就够了
        self.card = VerdictCard()
        lay.addWidget(self.card)

        # ② 三步引导（没有结果时显示，让用户知道下一步做什么）
        self.guide = QLabel(_md_to_html(
            "**怎么用**：把 .mat / .xls / .xlsx / .csv 文件拖进窗口 → 自动诊断 → 看上面的结论。\n"
            "没有文件？点「① 导入数据」里有示例说明；不确定说什么，直接看「导出报告」里的白话总结。"))
        self.guide.setWordWrap(True)
        self.guide.setTextFormat(2)          # 2 = RichText：让 ** 变成真加粗
        self.guide.setStyleSheet("color: #526360; font-size: 15px; padding: 6px 2px;")
        lay.addWidget(self.guide)

        self.table = ResultsTableWidget(0, 7)
        # 列名去术语：小白不需要知道"载荷档""依据"是什么
        self.table.setHorizontalHeaderLabels(
            ["文件", "结论", "模型置信度", "故障程度", "负载(HP)", "结论来源", "需要注意"])
        diag_header = self.table.horizontalHeader()
        diag_header.setMinimumSectionSize(64)
        diag_header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in (1, 2, 3, 4):
            diag_header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        diag_header.setSectionResizeMode(5, QHeaderView.Interactive)
        diag_header.resizeSection(5, 168)
        diag_header.setSectionResizeMode(6, QHeaderView.Stretch)
        self.table.setToolTip("表格内容可直接拖到资源管理器或 Excel 导出为 CSV / 表格")
        lay.addWidget(self.table, 1)

        # ③ 技术明细默认折叠 —— 默认就摆着一段 `state: OR` 对小白毫无帮助
        self.btn_detail = QPushButton("▸ 技术细节（给懂振动分析的人）")
        self.btn_detail.setCheckable(True)
        self.btn_detail.setFlat(True)
        self.btn_detail.setStyleSheet("text-align: left; color: #1565c0; border: none;")
        lay.addWidget(self.btn_detail)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setVisible(False)
        self.detail.setMaximumHeight(220)
        lay.addWidget(self.detail)
        self.btn_detail.toggled.connect(self._toggle_detail)

        self.btn_one.clicked.connect(self.diagnose_current)
        self.btn_all.clicked.connect(self.diagnose_all)
        self.btn_export.clicked.connect(self.export_csv)
        self.btn_cancel.clicked.connect(self.cancel_task)
        self.win.signal_changed.connect(self.refresh)

    def refresh(self) -> None:
        if not self.win.last_results:
            self.card.show_idle()
            self.guide.setVisible(True)
        self.combo.clear()
        for p in self.win.mat_files:
            self.combo.addItem(p.name, str(p))

    def _ask_sampling_rate(self, path: Path, exc) -> float | None:
        """问用户这个文件的采样率。返回 None 表示放弃这个文件。

        为什么必须问、不能默认：采样率一旦猜错，特征频率与包络谱会整体错位，
        而结论看起来仍然"正常" —— 这是本项目反复强调要避免的静默错误。
        """

        from PyQt5.QtWidgets import QInputDialog

        opts = ["12000 Hz（CWRU 12k 驱动端，最常见）",
                "48000 Hz（CWRU 48k 驱动端）",
                "25600 Hz（25.6 kHz 常见于其他采集器）",
                "其他（手动输入）"]
        box = QMessageBox(self)
        box.setWindowTitle("需要确认采样率")
        box.setIcon(QMessageBox.Question)
        box.setText(f"「{path.name}」里没有可用的采样率信息")
        box.setInformativeText(
            "文件里既没有能识别的时间列，「说明」表里也没写“采样率 xxxx Hz”。\n\n"
            "采样率决定特征频率与包络谱的横轴，**猜错会让结论整体错位、但看起来仍然正常**，"
            "所以需要你确认一次。\n\n"
            f"已读到：{getattr(exc, 'signal', lambda: None) and ''}"
            f"{len(getattr(exc, 'signal', []))} 个点，通道 {getattr(exc, 'channel', '未知')}。")
        box.setDetailedText(str(exc))
        yes = box.addButton("我去补采样率", QMessageBox.RejectRole)
        box.addButton("现在指定", QMessageBox.AcceptRole)
        box.exec_()
        if box.clickedButton() is yes:
            QMessageBox.information(
                self, "怎么补",
                "两种方式，任选其一：\n\n"
                "① 在 Excel 里加一列「时间（s）」，填真实时间戳；\n"
                "② 新增一个名为「说明」的工作表，写一行：采样率 12000 Hz\n\n"
                "补好后重新导入即可。")
            return None

        choice, ok = QInputDialog.getItem(
            self, "选择采样率", "这个文件的采样率是：", opts, 0, False)
        if not ok:
            return None
        if choice.startswith("12000"):
            return 12_000.0
        if choice.startswith("48000"):
            return 48_000.0
        if choice.startswith("25600"):
            return 25_600.0
        text, ok = QInputDialog.getDouble(
            self, "自定义采样率", "请输入采样率（Hz）：", 12_000.0, 100.0, 500_000.0, 0)
        return float(text) if ok else None

    def _run(self, path: Path):
        """**同步**诊断一条（供自检、单条快路径与后台任务共用）。

        真正的计算在 `gui/tasks.py::diagnose_one` 里 —— 那边不碰任何控件，
        所以既能在这里同步调用，也能放进 QThread。界面异步路径见 `diagnose_all`。
        """

        try:
            diag = self.win.diag
        except Exception as exc:                                   # noqa: BLE001
            raise _ModelNotReady(exc) from exc
        return diagnose_one(diag, path,
                            fs_choice=self.win._fs_choice,
                            ask_fs=self._ask_sampling_rate,
                            fs_override=self.win._fs_overrides.get(path),
                            rpm_override=self.win._rpm_choices.get(path))

    # ---------------------------------------------------------------- 后台执行
    def _busy(self) -> bool:
        th = getattr(self, "_task", None)
        return th is not None and th.isRunning()

    def _set_busy(self, busy: bool, total: int = 0) -> None:
        """运行期间禁用按钮并给进度条；结束恢复。

        ★ 审查 #6：原来靠 `processEvents()` 刷新，处理中仍可再点按钮 ——
          两个批次会同时改 `win.last_results`（重入）。现在**禁用 + 单任务**。
        """

        for b in (self.btn_one, self.btn_all, self.btn_export):
            b.setEnabled(not busy)
        self.btn_cancel.setVisible(busy)
        self.win.progress.setVisible(busy)
        if busy:
            self.win.progress.setMaximum(max(total, 1))
            self.win.progress.setValue(0)
        else:
            self.win.progress.setValue(0)

    def _start(self, paths: list[Path]) -> None:
        if self._busy():
            self.win.statusBar().showMessage("已有任务在运行，请等待或点「取消」", 4000)
            return
        try:
            diag = self.win.diag
        except Exception as exc:                                   # noqa: BLE001
            self.win._model_error(exc)
            return

        self._set_busy(True, len(paths))
        self.win.statusBar().showMessage(f"正在后台诊断 {len(paths)} 个文件…")

        rpm_choices = self.win._rpm_choices
        fs_overrides = self.win._fs_overrides

        def _job(progress, should_stop, ask):
            return diagnose_many(diag, paths,
                                 progress=progress,
                                 ask_fs=lambda name, msg: ask(name, msg),
                                 should_stop=should_stop,
                                 fs_choice=self.win._fs_choice,
                                 fs_overrides=fs_overrides,
                                 rpm_choices=rpm_choices)

        self._task = run_task(
            self, _job,
            on_progress=lambda done, total, msg: (
                self.win.progress.setValue(done),
                self.win.statusBar().showMessage(f"({done}/{total}) {msg}")),
            on_need_input=self._ask_sampling_rate_by_name,
            on_done=self._on_diag_done,
            on_failed=self._on_task_failed,
            on_cancelled=lambda: self._on_diag_done(
                {"results": [], "errors": [], "stopped": True}))

    def _ask_sampling_rate_by_name(self, path_name: str, message: str):
        """后台线程请求采样率 → 主线程弹窗（不跨线程碰控件）。"""

        # 目录缓存命中就不用弹
        for p in self.win.mat_files:
            if p.name == path_name:
                cached = self.win._fs_choice.get(str(p.parent))
                if cached is not None:
                    return cached
                return self._ask_sampling_rate(p, RuntimeError(message))
        return None

    def _on_task_failed(self, msg: str) -> None:
        self._set_busy(False)
        QMessageBox.critical(self, "任务失败", msg)

    def _on_diag_done(self, payload) -> None:
        self._set_busy(False)
        results = payload.get("results") or []
        errors = payload.get("errors") or []
        self.win.last_results = results
        self._fill_table(results)
        if results:
            self._show(results[0])
        if errors:
            head = "\n".join(f"· {n}：{m[:90]}" for n, m in errors[:6])
            more = f"\n……共 {len(errors)} 个文件读取失败" if len(errors) > 6 else ""
            QMessageBox.warning(self, "部分文件读取失败", head + more)
        if payload.get("stopped"):
            self.win.statusBar().showMessage("已取消", 5000)
        elif results:
            self.win.statusBar().showMessage(f"诊断完成：{len(results)} 条", 6000)

    def diagnose_current(self) -> None:
        if self.combo.count() == 0:
            QMessageBox.information(self, "提示", "请先在「数据管理」页导入振动数据文件（.mat/.xls/.xlsx/.csv）。")
            return
        self._start([Path(self.combo.currentData())])

    def diagnose_all(self) -> None:
        if not self.win.mat_files:
            QMessageBox.information(self, "提示", "请先导入振动数据文件（.mat/.xls/.xlsx/.csv）。")
            return
        self._start(list(self.win.mat_files))

    def cancel_task(self) -> None:
        th = getattr(self, "_task", None)
        if th is not None and th.isRunning():
            th.request_stop()
            self.win.statusBar().showMessage("正在取消…", 3000)

    def _fill_table(self, results) -> None:
        self.table.setRowCount(0)
        for r in results:
            v = r.verdict
            row = self.table.rowCount()
            self.table.insertRow(row)
            _st = v.get("state")
            note = ("；".join(r.warnings) if r.warnings
                    else str(v.get("applicability", ""))).replace("**", "")
            review = bool((getattr(r, "uncertainty", {}) or {}).get("review_required"))
            conf_text = self._conf_text(r.verdict.get("state_confidence"))
            if review:
                conf_text += " · 建议复核"
            origin = str(v.get("state_source", ""))
            path = str(v.get("state_path", ""))
            if "不一致" in origin:
                origin_short = f"两路不一致 · {path}" if path else "两路不一致"
            elif "一致" in origin:
                origin_short = f"两路一致 · {path}" if path else "两路一致"
            else:
                origin_short = path or origin or "—"
            cells = [
                r.source,
                # 结论写成人话：「外圈故障」，而不是「OR」
                self.describe_state(_st) if _st else "无结论",
                # ★ 用**最终选中路径**的置信度（verdict.state_confidence）。
                #   原来读的是 `r.cnn[...]`，于是"结论来自手工特征"时
                #   仍然展示 CNN 的置信度 —— 数字与结论不对应。
                conf_text,
                str(v.get("size") or "—"),
                str(v.get("load_hp") if v.get("load_hp") is not None else "—"),
                origin_short,
                note,
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                # 行高固定后长文本会省略；完整内容仍可通过悬停查看。
                item.setToolTip(text)
                self.table.setItem(row, c, item)
            self.table.setRowHeight(row, 46)
        # 自动并入「诊断历史」：单条与批量诊断都走这里，所以只需在这一处挂接。
        # 用信号而不是直接调用，是为了让历史页自己决定如何刷新（避免页面之间互相引用）。
        # 卡片：单条显示结论，批量显示汇总
        self.card.show_multi(results)
        self.guide.setVisible(False)

        added = self.win.history_page.add_results(results)
        self.win.history_changed.emit()
        if added:
            self.win.statusBar().showMessage(
                f"已累积 {added} 条新记录到「诊断历史」（总计 "
                f"{len(self.win.history_page._rows)} 条）", 6000)

    def _show(self, r) -> None:
        lines = [f"来源：{r.source}", f"文件类型：{r.file_kind}",
                 f"采样点 {r.n_samples}，可切窗 {r.n_windows}（窗长 {WINDOW}）",
                 f"转速：{'—' if r.rpm is None else f'{r.rpm:g} rpm'}", ""]
        if r.cnn:
            lines.append("CNN 双头路径：")
            lines.append("  类型概率：" + "，".join(f"{k} {v:.3f}" for k, v in r.cnn["state_probs"].items()))
            lines.append(f"  窗口一致率：{r.cnn.get('window_agreement', '—')}")
            if r.cnn.get("size_probs"):
                lines.append("  尺寸概率：" + "，".join(f"{k} {v:.3f}" for k, v in r.cnn["size_probs"].items()))
        if r.handcrafted:
            lines.append("")
            lines.append("手工特征路径（严重度以本路径为准，见决策记录 §I1）：")
            lines.append("  类型概率：" + "，".join(f"{k} {v:.3f}" for k, v in r.handcrafted["state_probs"].items()))
            if r.handcrafted.get("size_probs"):
                lines.append("  尺寸概率：" + "，".join(f"{k} {v:.3f}" for k, v in r.handcrafted["size_probs"].items()))
        lines += ["", "结论："]
        for k, v in r.verdict.items():
            lines.append(f"  {k}: {v}")
        if getattr(r, "uncertainty", None):
            u = r.uncertainty
            lines += ["", "可信度（校准 + 两路合并）：",
                      f"  CNN 温度 {u.get('temperature', {}).get('cnn', '—')}，"
                      f"RF 温度 {u.get('temperature', {}).get('rf', '—')}"
                      + ("（已校准）" if u.get("calibrated") else "（未校准，T=1）"),
                      "  贝叶斯平均：" + "，".join(f"{k} {v:.3f}" for k, v in
                                                 (u.get("bma_probs") or {}).items()),
                      f"  合成熵 {u.get('entropy', '—')}，前二余量 {u.get('margin', '—')}，"
                      f"两路{'一致' if u.get('paths_agree') else '不一致'}",
                      f"  CNN 窗口一致率 {u.get('window_agreement_cnn', '—')}，"
                      f"RF 窗口一致率 {u.get('window_agreement_rf', '—')}"]
            if u.get("review_required"):
                lines.append("  → 建议复核：" + "；".join(u.get("reasons") or []))
        if getattr(r, "severity", None) and r.severity.get("available"):
            s = r.severity
            lines += ["", "严重度交叉校验（模糊规则）：",
                      f"  判断：{s.get('level')}（分数 {s.get('score')}），"
                      f"与尺寸档的关系：{s.get('agreement') or '—'}"]
            for rule in (s.get("rules") or [])[:3]:
                lines.append(f"  触发：{rule.get('rule')}（{rule.get('strength')} → {rule.get('level')}）")
        if r.warnings:
            lines += ["", "⚠ 警告："] + [f"  {w}" for w in r.warnings]
        if r.blocked_notes:
            lines += ["", "说明："] + [f"  {n}" for n in r.blocked_notes]
        self.detail.setPlainText("\n".join(lines))

    def _conf_text(self, conf) -> str:
        if conf is None:
            return "—"
        return plain.confidence_pct(float(conf))

    def _toggle_detail(self, shown: bool) -> None:
        self.detail.setVisible(bool(shown))
        self.btn_detail.setText(("▾ " if shown else "▸ ") + "技术细节（给懂振动分析的人）")

    def describe_state(self, state) -> str:
        """把类型写成一句人话（表格"结论"列用）。"""

        from .plain import STATE_TITLE

        return STATE_TITLE.get(str(state), str(state))

    def export_csv(self) -> None:
        if not self.win.last_results:
            QMessageBox.information(self, "提示", "还没有诊断结果。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存诊断结果", "diagnosis_results.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["来源", "结论", "置信度", "严重度", "载荷档", "转速", "警告", "依据"])
            for r in self.win.last_results:
                w.writerow([r.source, r.verdict.get("state"),
                            r.verdict.get("state_confidence"),      # 最终路径的置信度
                            r.verdict.get("state_path", ""),        # 且记下结论来自哪条路径
                            r.verdict.get("size"), r.verdict.get("load_hp"), r.rpm,
                            "；".join(r.warnings), r.verdict.get("state_source")])
        QMessageBox.information(self, "完成", f"已导出 {path}")

    # -- 拖放落点
    def on_paths_dropped(self, paths: list[Path]) -> None:
        self.win.handle_dropped_paths(paths, page=self)


class RULPage(DropMixin, QWidget):
    """寿命预测：健康指标 + 预警等级 + RUL。"""

    drop_hint = "松开：载入该轴承文件夹（需含 acc_*.csv）"

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.btn_load = QPushButton("选择轴承文件夹…")
        self.btn_run = QPushButton("计算健康指标与 RUL")
        self.btn_run.setProperty("primary", True)
        self.btn_trend = QPushButton("仅看退化趋势（不报 RUL）")
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setProperty("danger", True)
        self.btn_cancel.setVisible(False)
        for w in (self.btn_load, self.btn_run, self.btn_trend, self.btn_cancel):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)

        split = QSplitter(Qt.Vertical)
        self.canvas, self.fig = _mpl_canvas()
        split.addWidget(self.canvas)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setPlaceholderText("选择一个 PRONOSTIA 轴承文件夹（内含 acc_*.csv）后点「计算」。"
                                     "注意：该数据集退化集中在寿命最后几个百分点，"
                                     "平台期的 RUL 数字主要由寿命先验决定，界面会明确标注。")
        split.addWidget(self.text)
        split.setSizes([600, 240])
        lay.addWidget(split)

        self.btn_load.clicked.connect(self.choose)
        self.btn_run.clicked.connect(lambda: self.run(with_rul=True))
        self.btn_trend.clicked.connect(lambda: self.run(with_rul=False))
        self.btn_cancel.clicked.connect(self.cancel_task)

    def choose(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择 PRONOSTIA 轴承文件夹（含 acc_*.csv）")
        if d:
            self.win.set_pronostia_dir(Path(d))
            self.text.setPlainText(f"已选择：{d}\n共 "
                                   f"{len(list(Path(d).glob('acc_*.csv')))} 个 acc 文件。点「计算」。")

    def run(self, with_rul: bool) -> None:
        if self.win.pronostia_dir is None:
            QMessageBox.information(self, "提示", "请先选择轴承文件夹。")
            return
        try:
            pred = self.win.new_rul_predictor()
        except Exception as exc:                           # noqa: BLE001
            QMessageBox.critical(self, "缺少 RUL 模型", str(exc))
            return
        folder = self.win.pronostia_dir
        if not sorted(folder.glob("acc_*.csv")):
            QMessageBox.information(self, "提示", "该文件夹里没有 acc_*.csv。")
            return
        th = getattr(self, "_task", None)
        if th is not None and th.isRunning():
            self.win.statusBar().showMessage("已有任务在运行，请等待或点「取消」", 4000)
            return

        # ★ 审查 #6：计算放进后台线程。原来这里是同步循环 + processEvents()，
        #   一个轴承 2803 个文件时界面会长时间无响应，而且能重复点击。
        self.btn_run.setEnabled(False)
        self.btn_cancel.setVisible(True)
        self.win.progress.setVisible(True)
        self.win.progress.setMaximum(1)
        self.win.progress.setValue(0)
        self.win.statusBar().showMessage(f"正在后台计算：{folder.name} …")

        def _job(progress, should_stop, _ask):
            return rul_run(pred, folder, with_rul=with_rul,
                           progress=progress, should_stop=should_stop)

        self._rul_with = with_rul
        self._task = run_task(
            self, _job,
            on_progress=lambda done, total, msg: (
                self.win.progress.setMaximum(max(total, 1)),
                self.win.progress.setValue(done),
                self.win.statusBar().showMessage(f"({done}/{total}) {msg}")),
            on_done=self._on_rul_done,
            on_failed=self._on_rul_failed,
            on_cancelled=lambda: self._on_rul_done(
                {"hi": [], "wz": [], "rul": [], "estimate": None,
                 "n_files": 0, "n_processed": 0, "n_total": 0,
                 "stopped": True}))

    def cancel_task(self) -> None:
        th = getattr(self, "_task", None)
        if th is not None and th.isRunning():
            th.request_stop()
            self.win.statusBar().showMessage("正在取消…", 3000)

    def _finish_busy(self) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setVisible(False)
        self.win.progress.setVisible(False)

    def _on_rul_failed(self, msg: str) -> None:
        self._finish_busy()
        QMessageBox.critical(self, "计算失败", msg)

    def _on_rul_done(self, payload) -> None:
        self._finish_busy()
        hi, wz = payload.get("hi") or [], payload.get("wz") or []
        rul = payload.get("rul") or []
        estimate = payload.get("estimate")
        with_rul = getattr(self, "_rul_with", True)
        if payload.get("stopped"):
            self.win.statusBar().showMessage("已取消", 5000)
        if hi:
            plot_health(self.fig, np.asarray(hi), np.asarray(wz),
                        np.asarray(rul) if with_rul else None)
            self.canvas.draw()

        folder = self.win.pronostia_dir
        n_processed = int(payload.get("n_processed", payload.get("n_files", 0)) or 0)
        n_total = int(payload.get("n_total", n_processed) or 0)
        lines = [f"\u8f7d\u627f\uff1a{folder.name if folder else '\u2014'}",
                 f"\u91c7\u6837\u6587\u4ef6\uff1a{n_processed}/{n_total} \u4e2a",
                 f"\u5df2\u8fd0\u884c\uff1a{n_processed * 10 / 3600:.2f} h", ""]
        default_temp = int(payload.get("temperature_default_count") or 0)
        if default_temp:
            lines.append(f"\u6e29\u5ea6\u6570\u636e\u4e0d\u53ef\u7528\uff0c{default_temp} \u4e2a\u6587\u4ef6\u4f7f\u7528\u8bad\u7ec3\u96c6\u9ed8\u8ba4\u6e29\u5ea6")
            temp_errors = payload.get("temperature_errors") or []
            if temp_errors:
                lines.append(f"\u6e29\u5ea6\u8bfb\u53d6/\u5339\u914d\u5931\u8d25\u8bb0\u5f55\uff1a{len(temp_errors)} \u6761")
        if estimate is not None and getattr(estimate, "ok", False):
            lines += [f"预警等级：{estimate.warning_level}（z = {estimate.warning_z}）"]
            if with_rul:
                lines.append(f"RUL 点预测：{estimate.rul_hours:.2f} h")
                lines.append(estimate.interval_text)
                lines += [f"是否可作依据：{'是' if estimate.informative else '否 —— 处于平台期'}", ""]
            else:
                lines += ["（按要求只给趋势，不给 RUL 数字）", ""]
            lines += ["说明："] + [f"  · {x}" for x in estimate.notes]
        else:
            lines.append("当前只记录趋势，未生成 RUL 数字。" if not with_rul else "样本不足，暂无 RUL 预测。")
        self.text.setPlainText("\n".join(lines))
        self.win.last_rul = estimate

    # -- 拖放落点
    def on_paths_dropped(self, paths: list[Path]) -> None:
        self.win.handle_dropped_paths(paths, page=self)


class HistoryPage(QWidget):
    """诊断历史 / 批量汇总：把多次诊断累积成一张总表，支持筛选与统计。

    为什么要它：报告表 9 的「数据管理」只解决了"导入"，没有解决"**管一批数据**"。
    实际使用中往往是分几次导入、每次诊断一批，最后需要一张能筛选、能统计的总表
    —— 评审关心的也正是"能不能管一批数据"。

    设计取舍：
      * **累积**而不是覆盖：`DiagnosisPage` 每次诊断的结果都会追加进来，
        按 (来源, mtime) 去重，重复诊断同一文件会更新而不是堆重复行。
      * **筛选在前端做**：数据量是几十到几百行，没必要上数据库；
        筛选条件（类型 / 尺寸 / 载荷 / 关键词 / 仅看可疑项）都是即时重算表格。
      * **统计单独一栏**：给出记录数、窗口数、各类型占比、**可疑项（低置信度或多窗口分歧）**，
        这是"汇总"真正的价值 —— 一眼看出哪些数据需要人工复核。
    """

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        self._rows: list[dict] = []          # 累积的历史行

        lay = QVBoxLayout(self)

        # -- 筛选行
        filt = QHBoxLayout()
        self.cb_state = QComboBox()
        self.cb_state.addItem("全部类型", None)
        for s in STATE_NAMES:
            self.cb_state.addItem(s, s)
        self.cb_size = QComboBox()
        self.cb_size.addItem("全部尺寸", None)
        for s in SIZE_NAMES[:3]:             # 0.028 无样本，不列
            self.cb_size.addItem(s, s)
        self.cb_load = QComboBox()
        self.cb_load.addItem("全部载荷", None)
        for i in range(4):
            self.cb_load.addItem(f"{i} HP", i)
        self.cb_suspect = QCheckBox("只看可疑项")
        self.edit_kw = QLineEdit()
        self.edit_kw.setPlaceholderText("关键词（匹配来源路径）")
        btn_clear = QPushButton("清空历史")
        btn_clear.setProperty("danger", True)
        row_add = ("类型：", self.cb_state, "尺寸：", self.cb_size, "载荷：", self.cb_load)
        for w in row_add:
            filt.addWidget(QLabel(w) if isinstance(w, str) else w)
        filt.addWidget(self.cb_suspect)
        filt.addWidget(QLabel("关键词："))
        filt.addWidget(self.edit_kw)
        filt.addWidget(btn_clear)
        filt.addStretch(1)
        lay.addLayout(filt)
        for w in (self.cb_state, self.cb_size, self.cb_load):
            # ★ 筛选变更必须**同时**刷新表格与统计（B09）。
            #   原来只连 refresh_table，于是筛选后表格只剩 1 条、
            #   统计栏还写着"当前筛选 2 条 / 窗口合计 6"——两者自相矛盾。
            #   改接 refresh_all（它会同步刷新两者）。
            w.currentIndexChanged.connect(self.refresh_all)
        self.cb_suspect.stateChanged.connect(self.refresh_all)
        self.edit_kw.textChanged.connect(self.refresh_all)
        btn_clear.clicked.connect(self.clear_history)

        # -- 统计栏
        self.summary = QLabel("暂无历史。在「故障诊断」页做一次诊断，结果会自动累积到这里。")
        self.summary.setObjectName("statStrip")
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(88)
        lay.addWidget(self.summary)

        # -- 总表
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["来源", "类型", "置信度", "尺寸", "载荷", "窗口一致率", "可疑", "依据"])
        hist_header = self.table.horizontalHeader()
        hist_header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, 7):
            hist_header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hist_header.setSectionResizeMode(7, QHeaderView.Stretch)
        self.table.setSortingEnabled(True)
        lay.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_csv = QPushButton("导出汇总 CSV（含筛选后的全部行）")
        btn_csv.clicked.connect(self.export_csv)
        self.btn_word = QPushButton("导出正式 Word 分析报告…")
        self.btn_word.setProperty("primary", True)
        self.btn_word.setToolTip("含摘要、总体统计（带分布图）、可疑项清单、逐条明细、"
                                 "结论与建议、方法说明与局限七章")
        self.btn_word.clicked.connect(self.export_word)
        btn_row.addWidget(self.btn_word)
        btn_row.addWidget(btn_csv)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self.win.history_changed.connect(self.refresh_all)

    # ---------------------------------------------------------------- 累积
    def add_results(self, results: list) -> int:
        """把一次诊断的结果并入历史，返回新增行数（按来源去重更新）。"""

        # ★ 去重键必须是**路径**而不是文件名（B07）。
        #   原来用 `res.source`（只有 `path.name`）当唯一键，于是
        #   `A/sample.mat` 与 `B/sample.mat` 会互相覆盖历史 ——
        #   CWRU 的不同采样率/载荷/子目录里同名文件很常见
        #   （`B007_0.mat` 到处都是），所以这不是边角情况。
        #   现在：键用完整路径，展示名仍用文件名。
        idx = {r.get("key") or r["source"]: i for i, r in enumerate(self._rows)}
        from .history_report import is_suspect

        added = 0
        for res in results:
            v = res.verdict
            # ★ 同样必须用**最终路径**的置信度（B05 遗留）
            conf = v.get("state_confidence")
            agree = min(res.cnn.get("window_agreement") or 1.0,
                        res.handcrafted.get("window_agreement") or 1.0)
            # 可疑判据统一放在 history_report.is_suspect() 里，报告与界面共用同一套规则 ——
            # 否则会出现"表格里标了可疑、报告里说不可疑"这种自相矛盾。
            # ⚠️ 判据必须比较**四分类状态**而不是标签字符串：CNN 的标签是位置粒度
            # （OR@6/OR@3/OR@12），手工特征是状态粒度（OR），直接比字符串会
            # 把正常的"外圈故障"误判成两路不一致（实测 14 条全被标可疑）。
            suspect, reasons = is_suspect(res)
            # ★ 去重键必须**规范化**：实测同一个文件用
            #   相对路径（`tmp.mat`）与绝对路径（`D:\....mat`）
            #   分别诊断一次，会在历史里留下**两条完全相同的记录**。
            #   用 resolve() 统一成绝对路径；只有真有路径时才解析，
            #   否则会把纯文件名拼成 cwd/文件名而改变原行为。
            _sp = getattr(res, "source_path", "") or ""
            if _sp:
                try:
                    full = str(Path(_sp).resolve())
                except (OSError, ValueError):
                    full = _sp
            else:
                full = res.source
            rowd = {
                "key": full,                 # 去重/更新用的稳定键（完整路径）
                "source": res.source,        # 展示用（文件名）
                "source_path": full,
                "state": v.get("state"),
                "conf": conf,
                "size": v.get("size"),
                "load": v.get("load_hp"),
                "agree": round(float(agree), 4),
                "suspect": suspect,
                "suspect_reasons": reasons,
                "basis": str(v.get("state_source", "")),
                "warn": "；".join(res.warnings),
                "n_windows": res.n_windows,
            }
            # ★ 用**稳定键**（完整路径），不是显示名 ——
            #   之前这里写的是 `key = rowd["source"]`（只有文件名），
            #   于是"设了 key 字段"被这一行悄悄覆盖，跨目录同名文件照样互相覆盖（B07）。
            key = rowd["key"]
            if key in idx:
                self._rows[idx[key]] = rowd
            else:
                idx[key] = len(self._rows)
                self._rows.append(rowd)
                added += 1
        return added

    def clear_history(self) -> None:
        if not self._rows:
            return
        if QMessageBox.question(self, "确认", f"清空 {len(self._rows)} 条历史记录？") \
                == QMessageBox.Yes:
            self._rows.clear()
            self.refresh_all()

    # ---------------------------------------------------------------- 筛选与展示
    def _filtered(self) -> list[dict]:
        state = self.cb_state.currentData()
        size = self.cb_size.currentData()
        load = self.cb_load.currentData()
        kw = self.edit_kw.text().strip().lower()
        only_susp = self.cb_suspect.isChecked()
        out = []
        for r in self._rows:
            if state and r["state"] != state:
                continue
            if size and r["size"] != size:
                continue
            if load is not None and r["load"] != load:
                continue
            if only_susp and not r["suspect"]:
                continue
            if kw and kw not in r["source"].lower():
                continue
            out.append(r)
        return out

    def refresh_all(self) -> None:
        self.refresh_table()
        self.refresh_summary()

    def refresh_table(self) -> None:
        rows = self._filtered()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            cells = [
                r["source"],
                r["state"] or "—",
                ("—" if r["conf"] is None else f"{r['conf']:.3f}"),
                r["size"] or "—",
                ("—" if r["load"] is None else f"{r['load']} HP"),
                f"{r['agree']:.3f}",
                "⚠" if r["suspect"] else "",
                r["basis"],
            ]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(i, c, item)
            self.table.setRowHeight(i, 46)
        self.table.setSortingEnabled(True)

    def refresh_summary(self) -> None:
        total = len(self._rows)
        if total == 0:
            self.summary.setText("暂无历史。在「故障诊断」页做一次诊断，结果会自动累积到这里。")
            return
        from collections import Counter

        rows = self._filtered()
        by_state = Counter(r["state"] for r in rows)
        by_load = Counter(r["load"] for r in rows)
        suspects = [r for r in rows if r["suspect"]]
        windows = sum(r["n_windows"] or 0 for r in rows)
        parts = [
            f"<b>历史 {total} 条</b>（当前筛选 {len(rows)} 条）",
            f"窗口合计 {windows}",
            "类型：" + "、".join(f"{k or '未知'} {v}" for k, v in by_state.most_common()),
            "载荷：" + "、".join(f"{k} HP {v}" for k, v in sorted(by_load.items(), key=lambda kv: (kv[0] is None, kv[0]))),
        ]
        if suspects:
            parts.append(f"<b style='color:#b00'>可疑 {len(suspects)} 条</b>"
                         "（置信度偏低 / 两路径不一致 / 窗口分歧，详见表格）")
        else:
            parts.append("无可疑项")
        # 拆行而不是用一整条长分隔符：窗口较窄时统计信息不会从右侧被裁掉。
        split_at = 2 if len(parts) > 2 else len(parts)
        first = "　|　".join(parts[:split_at])
        second = "　|　".join(parts[split_at:])
        self.summary.setText(first + (f"<br>{second}" if second else ""))

    # ---------------------------------------------------------------- 导出
    def export_csv(self) -> None:
        rows = self._filtered()
        if not rows:
            QMessageBox.information(self, "提示", "当前筛选结果为空。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出汇总", "诊断汇总.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["来源", "类型", "置信度", "尺寸", "载荷", "窗口一致率", "可疑", "依据", "警告", "窗口数"])
            for r in rows:
                w.writerow([r["source"], r["state"], r["conf"], r["size"], r["load"],
                            r["agree"], "是" if r["suspect"] else "", r["basis"], r["warn"],
                            r["n_windows"]])
        QMessageBox.information(self, "完成",
                                f"已导出 {len(rows)} 行到\n{path}\n\n"
                                "提示：也可以在本表里按住左键**直接拖到资源管理器或 Excel**。")

    def export_word(self) -> None:
        """导出正式 Word 批量分析报告（七章，含分布图与可疑项清单）。"""

        from .history_report import build_batch_report

        rows = self._filtered()
        if not rows:
            QMessageBox.information(self, "提示",
                                    "当前筛选结果为空，无法生成报告。\n"
                                    "请放宽筛选条件，或先做几次诊断。")
            return

        # 作者用输入框问，默认给个能直接用改的值；取消则中止（不要默默用默认名）
        from PyQt5.QtWidgets import QInputDialog

        author, ok = QInputDialog.getText(
            self, "报告信息", "编制人 / 单位（可留空，直接点 OK）：")
        if not ok:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出分析报告", "轴承故障诊断批量分析报告.docx", "Word 文档 (*.docx)")
        if not path:
            return

        filters = {
            "故障类型": self.cb_state.currentText() if self.cb_state.currentData() else "全部",
            "故障尺寸": self.cb_size.currentText() if self.cb_size.currentData() else "全部",
            "载荷工况": self.cb_load.currentText() if self.cb_load.currentData() is not None else "全部",
            "只看可疑项": "是" if self.cb_suspect.isChecked() else "否",
            "来源关键词": self.edit_kw.text().strip() or "（未设置）",
        }
        try:
            out = build_batch_report(
                Path(path), rows,
                title="轴承故障诊断批量分析报告",
                subtitle=f"共 {len(rows)} 条记录",
                author=author.strip(),
                filters=filters)
        except Exception as exc:                               # noqa: BLE001
            QMessageBox.critical(self, "导出失败",
                                 f"{type(exc).__name__}: {exc}\n\n"
                                 "若提示缺少 python-docx，请先安装该依赖。")
            return
        size_kb = out.stat().st_size / 1024
        self.win.statusBar().showMessage(f"分析报告已导出：{out.name}（{size_kb:.0f} KB）", 8000)
        QMessageBox.information(self, "完成",
                                f"分析报告已导出：\n{out.resolve()}\n\n"
                                f"共 {len(rows)} 条记录，约 {size_kb:.0f} KB。")


class ModelPage(QWidget):
    """模型管理（只读，D6：软件内不做训练）。"""

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)
        # 这一页文字多、技术性强，用 QTextBrowser 才能显示加粗强调
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(False)
        self.text.document().setDefaultStyleSheet(
            "h2 { color:#0c4a45; font-size:22px; font-weight:700; margin:4px 0 12px; }"
            "h3 { color:#0f6b63; font-size:17px; font-weight:700; margin:18px 0 6px; }"
            "p { color:#344844; font-size:15px; line-height:1.72; margin:4px 0; }"
            "b { color:#1f3c38; }")
        lay.addWidget(self.text)
        btn = QPushButton("重新加载模型信息")
        btn.clicked.connect(self.refresh)
        lay.addWidget(btn)

    def refresh(self) -> None:
        lines = [
            "=== 模型管理（维护页）===",
            "",
            "**日常诊断不需要来这一页。** 它只是把「软件当前用的是哪个模型、"
            "在公开数据集上测出多少准确率、以及它不适用于什么情况」列出来，",
            "方便你核对版本，或者在报告里引用指标。",
            "",
            "⚠️ 下面所有指标都是**在 CWRU / PRONOSTIA 这两个公开数据集上测的**。"
            "换设备、换工况、换采样率都不保证成立 —— 请务必读最后一段「能力边界」。",
            "",
            "按决策 D6，软件内**不提供训练功能**；训练脚本随源代码交付，"
            "成品用 ONNX Runtime 推理（不装 PyTorch，原因见决策记录 J20 的运行时约束）。",
            "",
        ]
        onnx = MODELS_DIR / "cnn1d_multitask.onnx"
        meta = MODELS_DIR / "diagnosis_onnx_meta.json"
        if onnx.exists() and meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            # ★ ONNX 的**外部权重文件**常被忽略：torch.onnx.export 把大权重写成同名
            #   `.onnx.data`，体积往往比主文件大一个量级（本项目 26.7 KB vs 780.5 KB）。
            #   只显示主文件会让人以为"模型只有 26 KB"，也容易在拷贝时漏掉它。
            wfile = onnx.with_suffix(onnx.suffix + ".data")
            wdesc = (f" + 外部权重 {wfile.name}（{wfile.stat().st_size / 1024:.1f} KB）"
                     if wfile.exists() else "（无外部权重文件）")
            lines += [f"◆ 诊断模型①：1D-CNN 双头"
                      f"（故障类型 {len(STATE_NAMES)} 类 + 故障尺寸 {len(SIZE_CLASSES)} 类）",
                      "   尺寸名义上 4 档（0.007 / 0.014 / 0.021 / 0.028 英寸），"
                      "但 0.028 在数据集里没有样本，推理时按故障类型屏蔽（决策 D16）。",
                      f"   模型：{onnx.name}（{onnx.stat().st_size / 1024:.1f} KB）{wdesc}",
                      f"   窗口长度：{m['window']} 点",
                      f"   归一化参数随模型交付：mean={m['norm']['mean']:.6f}，"
                      f"std={m['norm']['std']:.6f}（全窗统一 z-score）"]
            # 概率校准（温度缩放）：只让置信度更诚实，不改变任何分类结论
            cal_p = MODELS_DIR / "diagnosis_calibration.json"
            if cal_p.exists():
                try:
                    c = json.loads(cal_p.read_text(encoding="utf-8"))
                    mt = c.get("metrics") or {}
                    lines.append(
                        f"   概率校准：已拟合（CNN T={c.get('cnn_temperature')}，"
                        f"RF T={c.get('rf_temperature')}）")
                    ev = _model_evidence()
                    oof = ((ev.get("calibration") or {}).get("oof") or {})
                    if oof:
                        lines.append(
                            f"      部署值在同批 {c.get('n_records')} 条记录上拟合/评估（非独立）；"
                            f"按记录交叉拟合的样本外 ECE："
                            f"CNN {oof.get('oof_ece_cnn_before')}→{oof.get('oof_ece_cnn_after')}，"
                            f"RF {oof.get('oof_ece_rf_before')}→{oof.get('oof_ece_rf_after')}")
                        folds = (ev.get("calibration") or {}).get("folds") or []
                        if folds:
                            lines.append(
                                "      两折校准权重（CNN/RF）："
                                + "；".join(f"{f.get('w_cnn')}/{f.get('w_rf')}" for f in folds)
                                + "（不稳定，等权融合作为对照）")
                        rv = (ev.get("calibration") or {}).get("review") or {}
                        if rv.get("n"):
                            lines.append(
                                f"      复核提示：{rv.get('flagged')}/{rv.get('n')} 条记录触发"
                                f"（测试集无记录级错误，暂无法评估其增益）")
                    else:
                        lines.append(
                            f"      窗口级 ECE：CNN {mt.get('ece_cnn_before')}→{mt.get('ece_cnn_after')}"
                            f"，RF {mt.get('ece_rf_before')}→{mt.get('ece_rf_after')}"
                            f"（同批拟合/评估，非独立）")
                    lines.append("      校准只改变概率的软硬，不改变分类结论")
                except Exception:                                # noqa: BLE001
                    lines.append("   概率校准：文件存在但读取失败（推理会退化为未校准 T=1）")
            else:
                lines.append("   概率校准：未拟合（置信度按原始 softmax，可能过度自信）"
                             "；运行 python -m bfda_models.calibrate_diagnosis 可生成")
            rep = REPORTS_DIR / "diagnosis_multitask.json"
            if rep.exists():
                r = json.loads(rep.read_text(encoding="utf-8"))
                cv = r.get("cv_train_pool", {})
                lines += [f"   测试集（{r['test']['n_records']} 条记录 / {r['test']['n_windows']} 窗）："
                          f"类型 {r['test']['state']['accuracy']}，尺寸 {r['test']['size']['accuracy']}"]
                # 两处口径差异必须写明，否则并排显示会误导：
                #   测试集 = 12k 原生测试集；训练池 = 是否含 48k 增广
                #   CV   = 只在 12k 训练池上轮转（**不含** 48k 增广）
                aug = r.get("augment_48k") or {}
                if aug.get("enabled"):
                    lines.append(
                        f"   训练池：12k {aug.get('baseline_windows')} 窗 + "
                        f"48k 抽取 {aug.get('added_windows')} 窗（{aug.get('added_records')} 条记录）"
                        f" = {aug.get('total_windows')} 窗")
                    lines.append(
                        f"   48k 增广：已排除 {aug.get('excluded_source_cells')} 个"
                        f"与测试记录同源（同类型/尺寸/载荷）的录制，避免训练污染")
                if cv.get("state_accuracy_mean") is not None:
                    lines.append(
                        f"   交叉验证（{cv.get('n_splits', '?')} 折，按记录分组）："
                        f"类型 {cv['state_accuracy_mean']} ± {cv.get('state_accuracy_std', '?')}，"
                        f"尺寸 {cv['size_accuracy_mean']} ± {cv.get('size_accuracy_std', '?')}"
                        + ("（12k 训练池上轮转，不含 48k 增广）"
                           if aug.get("enabled") else ""))
                    lines.append(
                        "   交叉验证比「固定测试集」更能反映稳定性 —— "
                        "测试集只有 14 条记录，单次成绩容易被样本组成带偏")
                else:
                    # 数据缺失就明说，不要显示 "None" —— 那看起来像个 bug
                    lines.append("   换载荷交叉验证：未运行"
                                 "（重训时加上 --cv 即可生成，命令见 docs/reproducibility.md §4）")
        else:
            lines.append("◆ 未找到 CNN ONNX 模型（models/cnn1d_multitask.onnx）")

        cons = REPORTS_DIR / "onnx_export_consistency.json"
        if cons.exists():
            c = json.loads(cons.read_text(encoding="utf-8"))
            d, rr = c["diagnosis"], c["rul"]
            lines += ["", "◆ ONNX 与 PyTorch 数值一致性（上线前必查）",
                      f"   诊断：state 最大差 {d['state_max_abs_diff']:.3e}，"
                      f"类别逐样本一致 {d['state_class_agreement']} ⇒ {'通过' if d['pass'] else '未通过'}",
                      f"   RUL：最大差 {rr['max_abs_diff']:.3e} ⇒ {'通过' if rr['pass'] else '未通过'}"]

        rf = MODELS_DIR / "diagnosis_rf.joblib"
        meta = MODELS_DIR / "handcrafted_features.json"
        if rf.exists() and meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            lines += ["", "◆ 手工特征随机森林（类型 + 尺寸）",
                      f"   模型：{rf.name}（{rf.stat().st_size / 1024:.1f} KB）",
                      f"   特征：{len(m['feature_names'])} 维"
                      f"（时域统计 11 + 频谱 3 + 故障频率能量比 4）",
                      f"   测试集：类型 {m['test']['state_acc']}，尺寸 {m['test']['size_acc']}"]
            if m.get("augment_48k"):
                lines.append("   训练池：同 CNN（含 48k 抽取样本，已排除与测试记录同源者）")
            lines.append("   注：严重度判定以本路径为准（决策记录 §I1 实测其在尺寸维度更强）")
            lines += ["   严重度交叉校验：模糊规则（峭度 / 峰值因子 / 故障频率比）"
                      "给出 轻微/中等/较重，与本路径的尺寸档不一致时提示复核",
                      "      它只做交叉校验与解释，不覆盖最终结论"]
        else:
            lines.append("◆ 未找到手工特征模型")

        rul = MODELS_DIR / "rul_lstm.onnx"
        rep = REPORTS_DIR / "rul_report.json"
        if rul.exists():
            lines += ["", "◆ LSTM 剩余寿命预测", f"   模型：{rul.name}"]
            if rep.exists():
                r = json.loads(rep.read_text(encoding="utf-8"))
                scope = "全量（各模型自己的有效行）"
                ev = _model_evidence()
                full = (ev.get("rul") or {}).get("full") or {}
                lstm = full.get("lstm") or r["models"][scope]["LSTM"]
                svr = full.get("svr") or {}
                med = full.get("median") or {}
                lines += [f"   整体 MAE {lstm['mae_h']} h，RMSE {lstm['rmse_h']} h"
                          f"（评估 {len(r['test_bearings'])} 个轴承 / 训练 {len(r['train_bearings'])} 个）",
                          "   分段 MAE：" + "；".join(
                              f"{s['segment'].split('（')[0]} {s['mae_h']} h"
                              for s in lstm["segments"] if s.get("n"))]
                if svr:
                    lines.append(f"   SVR 整体 MAE {svr['mae_h']} h；"
                                 f"中位数寿命基线 {med.get('mae_h')} h（训练集寿命先验口径）")
                late = [s for s in lstm["segments"] if s.get("n")]
                late_med = [s for s in (med.get("segments") or []) if s.get("n")]
                if late and late_med:
                    lines.append(
                        f"   末期（{late[-1]['segment']}）：LSTM {late[-1]['mae_h']} h，"
                        f"中位数寿命基线 {late_med[-1]['mae_h']} h；"
                        "末期误差较大，需结合预警与趋势判断")
                cov = ((ev.get("rul") or {}).get("coverage") or [])
                if cov:
                    txt = "；".join(
                        f"{c['segment']} 覆盖 {c['coverage']:.1%}、宽 {c['mean_width_h']:.2f} h"
                        for c in cov)
                    lines.append(f"   80% 目标区间实际：{txt}（偏宽，仅作风险提示）")
                else:
                    lines.append("   注意：该数据集退化集中在寿命最后几个百分点，"
                                 "平台期预测以寿命先验为主（界面会标注）")
        else:
            lines.append("")
            lines.append("◆ 未找到 RUL ONNX 模型")

        lines += ["", "=== 能力边界（务必阅读）===",
                  "· 诊断模型只在 CWRU 12 kHz 驱动端 DE 通道、0~3 HP、约 1718~1797 rpm 上训练与验证；"
                  "喂入其他采样率/测点/工况的数据，软件会提示但不保证结论正确。",
                  "· 外圈故障无 0.028 英寸样本，推理时该类别被屏蔽并附说明（决策 D16）。",
                  "· 48 kHz 数据会被**重采样到 12 kHz** 再诊断，实际只用到 0~6 kHz 的信息。"
                  "实测 48k 记录约 93% 的能量在 6~18 kHz 共振带，这一段没有使用 —— "
                  "不是没有价值，而是现有模型没有能力用它（决策 J30）。",
                  "· PRONOSTIA 退化集中在寿命最后几个百分点，平台期 RUL 主要由寿命先验决定。",
                  "· 寿命预测区间来自留出轴承校准，目标覆盖率由报告记录；它不是严格置信区间，"
                  "现场数据仍需重新验证覆盖率。",
                  "· 包络谱页用于机理参考：已实测某特征频率属试验台共模成分（与轴承无关），"
                  "所以不能单凭某个谱峰位置就判故障，判定以模型结论为准。"]
        self.text.setHtml(_model_doc_html(lines))


class ReportPage(QWidget):
    """报告导出（D20：.docx）。"""

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        lay = QVBoxLayout(self)

        intro = QLabel(
            "把本次诊断、寿命预测与模型信息整理成一份可归档的 Word 报告。"
            "默认选项已适合大多数场景，导出前可按需取消不需要的章节。")
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #526360;")
        lay.addWidget(intro)

        panels = QHBoxLayout()
        panels.setSpacing(16)

        box1 = QGroupBox("报告内容")
        box1.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        v1 = QVBoxLayout(box1)
        v1.setSpacing(4)
        self.cb_diag = QCheckBox("包含诊断结果（当前表格里的全部记录）")
        self.cb_rul = QCheckBox("包含寿命预测结果")
        self.cb_model = QCheckBox("包含模型与评估指标")
        self.cb_bound = QCheckBox("包含能力边界与适用范围说明")
        for cb in (self.cb_diag, self.cb_rul, self.cb_model, self.cb_bound):
            cb.setChecked(True)
            v1.addWidget(cb)
        panels.addWidget(box1, 2)

        box2 = QGroupBox("报告标题与作者")
        box2.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        v2 = QVBoxLayout(box2)
        v2.setSpacing(8)
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        title_label = QLabel("标题")
        title_label.setMinimumWidth(36)
        self.title = QPlainTextEdit("轴承故障诊断与寿命预测结果报告")
        self.title.setMaximumHeight(52)
        self.title.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        title_row.addWidget(title_label)
        title_row.addWidget(self.title, 1)
        author_row = QHBoxLayout()
        author_row.setSpacing(10)
        author_label = QLabel("作者")
        author_label.setMinimumWidth(36)
        self.author = QPlainTextEdit("")
        self.author.setMaximumHeight(52)
        self.author.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.author.setPlaceholderText("作者 / 单位（可留空）")
        author_row.addWidget(author_label)
        author_row.addWidget(self.author, 1)
        v2.addLayout(title_row)
        v2.addLayout(author_row)
        panels.addWidget(box2, 3)
        lay.addLayout(panels)

        action_row = QHBoxLayout()
        btn = QPushButton("导出 Word 报告 (.docx)")
        btn.setProperty("primary", True)
        btn.setMinimumWidth(210)
        btn.clicked.connect(self.export)
        action_row.addWidget(btn)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #526360;")
        action_row.addWidget(self.status, 1)
        lay.addLayout(action_row)
        lay.addStretch(1)

    def export(self) -> None:
        from .report import build_report

        if self.cb_diag.isChecked() and not self.win.last_results:
            QMessageBox.information(self, "提示", "还没有诊断结果，请先在「故障诊断」页跑一次。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存报告", "轴承诊断报告.docx", "Word 文档 (*.docx)")
        if not path:
            return
        try:
            out = build_report(
                Path(path),
                title=self.title.toPlainText().strip() or "轴承故障诊断与寿命预测结果报告",
                author=self.author.toPlainText().strip(),
                results=self.win.last_results if self.cb_diag.isChecked() else [],
                rul=self.win.last_rul if self.cb_rul.isChecked() else None,
                include_model=self.cb_model.isChecked(),
                include_boundary=self.cb_bound.isChecked(),
            )
        except Exception as exc:                           # noqa: BLE001
            QMessageBox.critical(self, "导出失败", f"{type(exc).__name__}: {exc}")
            return
        self.status.setText(f"已导出：{out.resolve()}")
        QMessageBox.information(self, "完成", f"报告已导出：\n{out.resolve()}")


# --------------------------------------------------------------------- 主窗口

class MainWindow(QMainWindow):
    signal_changed = pyqtSignal()
    history_changed = pyqtSignal()

    def _model_error(self, exc: Exception) -> None:
        """统一展示「模型装载失败」，避免异常逃到顶层把程序带崩。

        ★ 为什么放在 MainWindow（B10）：
        它原本定义在 `SignalPage` 里，而 `DiagnosisPage` 也要用它
        —— 两个页面是平级类，互相看不到对方的方法，于是调用时报
        `AttributeError: 'DiagnosisPage' object has no attribute '_model_error'`
        —— **原始的模型加载错误变成了一个更难懂的 AttributeError**。
        现在放在主窗口上，所有页面通过 `self.win` 共用同一份实现。
        """

        from PyQt5.QtWidgets import QMessageBox

        QMessageBox.critical(
            self, "模型未就绪",
            f"这个操作需要先加载诊断模型，但加载失败了：\n\n"
            f"{type(exc).__name__}: {exc}\n\n"
            "程序不会退出，你可以先到「模型管理」页查看模型状态，"
            "或按上面提示修正后重试。")

    def __init__(self) -> None:
        super().__init__()
        app = QApplication.instance()
        if app is not None:
            apply_theme(app)
        self.setWindowTitle("轴承故障诊断与寿命预测系统")
        self.resize(1360, 900)
        self.setMinimumSize(1060, 720)

        self.mat_files: list[Path] = []
        self.pronostia_dir: Path | None = None
        self.last_results: list = []
        self.last_rul = None
        self._diag = None
        self._rul = None
        self._dragged_files: list[Path] = []      # "拖出导出"产生的临时文件，退出时清理
        self._dragging_out = False                 # 正在从结果表拖出：不要当成文件导入
        # 文件里没写采样率时，用户选过的值按**目录**记住，批量诊断不会反复弹窗
        self._fs_choice: dict[str, float] = {}
        self._fs_overrides: dict[Path, float] = {}
        self._rpm_choices: dict[Path, float] = {}

        shell = QWidget()
        shell.setObjectName("appShell")
        shell_lay = QVBoxLayout(shell)
        shell_lay.setContentsMargins(20, 18, 20, 0)
        shell_lay.setSpacing(0)

        header = QFrame()
        header.setObjectName("appHeader")
        header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        header_lay = QHBoxLayout(header)
        header_lay.setContentsMargins(22, 14, 18, 14)
        header_lay.setSpacing(18)
        brand = QVBoxLayout()
        brand.setSpacing(2)
        kicker = QLabel("BEARING DIAGNOSTICS / WORKBENCH")
        kicker.setObjectName("appKicker")
        title = QLabel("轴承故障诊断与寿命预测")
        title.setObjectName("appTitle")
        subtitle = QLabel("从振动数据到可解释结论 · 6 个步骤 + 1 个维护页")
        subtitle.setObjectName("appSubtitle")
        brand.addWidget(kicker)
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header_lay.addLayout(brand, 1)

        # 原理图入口做成 HTML 超链接按钮：QPushButton 的点击在个别环境下
        # 会被拖放过滤器/窗口合成吞掉，QLabel 的 <a href> 由 linkActivated
        # 直接驱动，行为可被自检精确验证。
        self.link_guide = QLabel()
        self.link_guide.setObjectName("guideLink")
        self.link_guide.setTextFormat(Qt.RichText)
        self.link_guide.setText(
            '<a href="open-diagnosis-guide" style="color:#f7faf8;'
            ' text-decoration:none;">诊断原理 · 图解 →</a>')
        self.link_guide.setOpenExternalLinks(False)
        self.link_guide.setTextInteractionFlags(
            Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.link_guide.setFocusPolicy(Qt.StrongFocus)
        self.link_guide.setCursor(Qt.PointingHandCursor)
        self.link_guide.setToolTip("点击用浏览器打开面向零基础读者的独立介绍页，可离线浏览")
        # 富文本里的链接默认取调色板 Link 颜色；显式设白，避免深色标题栏上
        # 出现深青色链接（对比度不足）。
        link_palette = self.link_guide.palette()
        link_palette.setColor(QPalette.Link, QColor("#f7faf8"))
        link_palette.setColor(QPalette.LinkVisited, QColor("#f7faf8"))
        self.link_guide.setPalette(link_palette)
        self.link_guide.linkActivated.connect(self.open_diagnosis_guide)
        header_lay.addWidget(self.link_guide, 0, Qt.AlignVCenter)
        shell_lay.addWidget(header)

        self.tabs = QTabWidget()
        shell_lay.addWidget(self.tabs, 1)
        self.setCentralWidget(shell)
        self.data_page = DataPage(self)
        self.signal_page = SignalPage(self)
        self.diag_page = DiagnosisPage(self)
        self.history_page = HistoryPage(self)          # 诊断历史 / 批量汇总
        self.rul_page = RULPage(self)
        self.model_page = ModelPage(self)
        self.report_page = ReportPage(self)
        # 页签名加序号：小白最常问的是"我该从哪开始"。主流程 ①→⑥，
        # 「模型管理」是维护性页面，不参与编号。
        for w, name in ((self.data_page, "① 导入数据"),
                        (self.signal_page, "② 查看波形"),
                        (self.diag_page, "③ 诊断结论"),
                        (self.history_page, "④ 历史汇总"),
                        (self.rul_page, "⑤ 寿命预测"),
                        (self.report_page, "⑥ 导出报告"),
                        (self.model_page, "⚙ 模型管理")):
            self.tabs.addTab(w, name)

        # 页面采用统一的留白和纵向节奏；表格统一行高，避免长警告把整行撑高。
        for page in (self.data_page, self.signal_page, self.diag_page,
                     self.history_page, self.rul_page, self.model_page, self.report_page):
            layout = page.layout()
            if layout is not None:
                layout.setContentsMargins(20, 6, 20, 18)
                layout.setSpacing(14)
        for table in self.findChildren(QTableWidget):
            table.setAlternatingRowColors(True)
            table.setShowGrid(False)
            table.setWordWrap(False)
            table.setTextElideMode(Qt.ElideRight)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(46)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress, 1)
        self.statusBar().showMessage("就绪")

        # 拖放：主窗口自己也接受（拖到状态栏/页签栏空白处也能用），
        # 各页签另有自己的处理逻辑（见 DropMixin），提示层是全局共享的一个。
        self.setAcceptDrops(True)
        # ★ 页签容器也必须打开：它是页面之上的那一层，Qt 里"光标下最上层接受拖放的
        #   控件"决定事件给谁；QTabWidget 默认 acceptDrops=False，会整段挡掉。
        self.tabs.setAcceptDrops(True)
        self.drop_overlay = DropOverlay(self.tabs)
        self.drop_overlay.setGeometry(self.tabs.rect())
        # 子控件也要能转发拖放事件，否则"拖到表格上"会毫无反应。
        # 只对实现了 DropMixin 的页面做 —— 历史页不接受拖入（它的数据来自诊断结果），
        # 用 isinstance 判断而不是硬编码页面列表，以后加页不会漏。
        for page in (self.data_page, self.signal_page, self.diag_page,
                     self.history_page, self.rul_page):
            if isinstance(page, DropMixin):
                page.install_drop_filter_on_children()

        # 历史/模型/报告页不是 DropMixin，但页内文本框/表格默认会吞掉文件拖放。
        # 统一装转发器，保证“拖到窗口任意位置”真的成立。
        self._drop_forwarder = DropForwarder(self)
        for page in (self.history_page, self.model_page, self.report_page):
            self._install_drop_forwarder(page)

        # 应用级路由：表格/文本框会按自己的 dragDropMode 吞事件，
        # 必须在事件到达它们之前接管；页面级过滤器保留作兜底。
        self._drop_router = WindowDropRouter(self)
        QApplication.instance().installEventFilter(self._drop_router)

        self.model_page.refresh()

    # pyqtSignal 需要类属性，已在类体开头声明（signal_changed）

    def open_diagnosis_guide(self, *_args) -> None:
        """用浏览器打开离线图文说明，并在界面上给出可见回执。"""

        guide = diagnosis_guide_path()
        if guide is None:
            tried = "\n".join(f"  · {p}" for p in diagnosis_guide_candidates())
            QMessageBox.information(
                self, "未找到说明页",
                "没有找到独立介绍页 docs/diagnosis-guide.html。\n\n"
                "已检查以下位置：\n" + tried +
                "\n\n请确认该文件随软件完整解压。")
            return

        self.statusBar().showMessage("正在打开诊断原理图解…")
        QApplication.setOverrideCursor(Qt.BusyCursor)
        try:
            handler = open_local_document(guide)
        except Exception as exc:                               # noqa: BLE001
            box = QMessageBox(QMessageBox.Critical, "无法打开浏览器",
                              f"诊断原理页已找到，但系统未能打开浏览器：\n\n"
                              f"{type(exc).__name__}: {exc}\n\n"
                              f"文件位置：\n{guide}", QMessageBox.NoButton, self)
            box.setDetailedText("已尝试的打开方式：\n"
                                + "\n".join(f"· {name}" for name, _ in browser_executables())
                                + "\n· Windows Shell / Qt / Python 默认浏览器")
            folder_btn = box.addButton("打开所在文件夹", QMessageBox.ActionRole)
            copy_btn = box.addButton("复制文件路径", QMessageBox.ActionRole)
            box.addButton(QMessageBox.Close)
            box.exec_()
            if box.clickedButton() is copy_btn:
                QApplication.clipboard().setText(str(guide))
                self.statusBar().showMessage("原理图路径已复制，可直接粘贴到浏览器", 8000)
            elif box.clickedButton() is folder_btn:
                reveal_in_explorer(guide)
                self.statusBar().showMessage("已在资源管理器中定位原理图文件", 8000)
            else:
                self.statusBar().showMessage("未能自动打开浏览器", 8000)
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.statusBar().showMessage(f"已通过 {handler} 打开诊断原理图解", 8000)
        # 浏览器可能被已打开的窗口挡在后面；在链接下方给一个短暂的可见回执。
        anchor = self.link_guide.mapToGlobal(
            QPoint(0, self.link_guide.height() + 4))
        QToolTip.showText(anchor, f"已在 {handler} 中打开诊断原理图解", self.link_guide)

    # ---------------------------------------------------------------- 拖放
    def _install_drop_forwarder(self, page: QWidget) -> None:
        """给非 DropMixin 页面（历史/模型/报告）装上统一的文件拖放转发。"""

        page.setAcceptDrops(True)
        page.installEventFilter(self._drop_forwarder)
        for child in page.findChildren(QWidget):
            child.installEventFilter(self._drop_forwarder)
            child.setAcceptDrops(True)

    def closeEvent(self, event) -> None:                       # noqa: N802, ANN001
        app = QApplication.instance()
        router = getattr(self, "_drop_router", None)
        if app is not None and router is not None:
            app.removeEventFilter(router)
            self._drop_router = None
        super().closeEvent(event)

    def note_unsupported_drop(self, mime, show_box: bool = False) -> None:  # noqa: ANN001
        """拖入内容不支持时给出可操作提示，避免“静默无反应”。"""

        msg = unsupported_drop_message(mime)
        self.statusBar().showMessage(msg, 10000)
        if show_box:
            QMessageBox.information(self, "无法导入", msg)

    def show_drop_hint(self, active: bool, hint: str = "") -> None:
        """显示/收起全窗口拖放提示层。"""

        if active:
            self.drop_overlay.set_hint(hint or "松开即可导入")
            self.drop_overlay.setGeometry(self.tabs.rect())
            self.drop_overlay.raise_()
            self.drop_overlay.show()
        else:
            self.drop_overlay.hide()

    def resizeEvent(self, event) -> None:                      # noqa: N802, ANN001
        super().resizeEvent(event)
        if hasattr(self, "drop_overlay"):
            self.drop_overlay.setGeometry(self.tabs.rect())

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if getattr(self, "_dragging_out", False):
            return
        paths = local_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.show_drop_hint(True, describe_drop(paths))
            return
        if event.mimeData().hasUrls():
            self.note_unsupported_drop(event.mimeData())
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        self.show_drop_hint(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:            # noqa: N802
        if getattr(self, "_dragging_out", False):
            return
        self.show_drop_hint(False)
        all_paths = local_paths(event.mimeData(), supported_only=False)
        supported = local_paths(event.mimeData())
        if supported:
            event.acceptProposedAction()
            self.handle_dropped_paths(all_paths, page=self.tabs.currentWidget())
            return
        if event.mimeData().hasUrls():
            self.note_unsupported_drop(event.mimeData(), show_box=True)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _current_hint(self) -> str:
        page = self.tabs.currentWidget()
        return getattr(page, "drop_hint", "松开即可导入")

    # -- 各页拖入后的统一入口
    def handle_dropped_paths(self, paths: list[Path], page: QWidget | None = None) -> None:
        """按拖入内容的形态 + 当前页签决定做什么，并在状态栏说明决定了什么。

        设计原则：**先按数据形态分流，再叠加当前页签的意图**。
        比如拖一个轴承文件夹时，无论从哪页拖进来都该去寿命预测页；
        拖 `.mat` 时若正在「故障诊断」页，就顺手把诊断也跑了。
        """

        # 统一在这里收起提示层：不能在 `DropMixin.dropEvent` 里收，
        # 因为真实拖放流程是 **dragEnter(子页) → dragLeave(子页) → drop(主窗口)**，
        # dragLeave 会先于 drop 把提示层收掉，看起来正常，但如果哪天事件顺序变了
        # 或某页直接调用本方法（例如拖到主窗口空白处），提示层就会留在屏幕上。
        # 放在这个"所有落点都会经过"的入口里，行为才确定。
        self.show_drop_hint(False)

        mats, bearings, others = classify_drop(paths)
        page = page or self.tabs.currentWidget()
        actions: list[str] = []

        if mats:
            count = self.data_page.show_imported(mats)
            if count == 0:
                actions.append("已跳过未填写采样率或转速的文件")
            elif page is self.data_page:
                actions.append(f"已导入 {count} 个振动数据文件（停留本页）")
            else:
                actions.append(f"导入 {count} 个振动数据文件")
                # 从信号页拖入：直接把第一条画出来
                if page is self.signal_page:
                    self.signal_page.combo.setCurrentIndex(0)
                    self.signal_page.plot_current()
                    actions.append("已绘制波形")
                # 从诊断页拖入：直接出结论
                elif page is self.diag_page:
                    self.diag_page.combo.setCurrentIndex(0)
                    self.diag_page.diagnose_current()
                    actions.append("已诊断第 1 条")
                else:
                    self.diag_page.combo.setCurrentIndex(0)
                    self.diag_page.diagnose_all()
                    self.tabs.setCurrentWidget(self.diag_page)
                    actions.append(f"已诊断 {count} 个文件，结论见「③ 诊断结论」")

        if bearings:
            d = bearings[0]
            self.set_pronostia_dir(d)
            self.tabs.setCurrentWidget(self.rul_page)
            n = len(list(d.glob("acc_*.csv")))
            extra = ("" if len(bearings) == 1
                     else f"\n（拖入的目录下有 {len(bearings)} 个轴承，先载入第一个）")
            self.rul_page.text.setPlainText(
                f"已拖入轴承文件夹：{d}\n共 {n} 个 acc 文件。{extra}\n"
                f"点「计算健康指标与 RUL」开始。")
            actions.append(f"载入轴承文件夹 {d.name}（{n} 个 acc）")

        if others:
            names = "、".join(p.name for p in others[:3])
            actions.append(f"忽略了 {len(others)} 个不支持的项目（{names}）")
            QMessageBox.information(
                self, "部分内容未导入",
                "只支持两类拖入内容：\n"
                "  · 诊断用：CWRU 风格的 `.mat`，或含 DE 振动数据的 `.xls` / `.xlsx` / `.csv`"
                "（或含这些文件的文件夹）\n"
                "  · 寿命预测用：含 `acc_*.csv` 的轴承文件夹\n\n"
                f"以下内容未导入：\n  {names}")

        if not mats and not bearings and not others:
            QMessageBox.information(self, "没有可取的内容", "拖入的内容里没有本地文件或文件夹。")

        self.statusBar().showMessage("拖放：" + "；".join(actions) if actions else "拖放：无动作")

    # -- 模型装载（惰性，缺模型时给出可操作提示）
    @property
    def diag(self) -> Diagnostician:
        if self._diag is None:
            try:
                self._diag = Diagnostician.load()
            except Exception as exc:                       # noqa: BLE001
                QMessageBox.critical(
                    self, "缺少模型文件",
                    f"{exc}\n\n请先在项目根目录运行训练脚本生成模型，再启动界面。")
                raise
        return self._diag

    def new_rul_predictor(self):
        from ..rul_predictor import RULPredictor

        return RULPredictor.load()

    def set_mat_files(self, paths: list[Path], *, rpm_choices: dict[Path, float] | None = None,
                      fs_overrides: dict[Path, float] | None = None) -> None:
        self.mat_files = list(paths)
        self._rpm_choices = dict(rpm_choices or {})
        self._fs_overrides = dict(fs_overrides or {})
        for page in (self.signal_page, self.diag_page):
            page.refresh()
        self.statusBar().showMessage(f"已载入 {len(paths)} 个振动数据文件")

    def set_pronostia_dir(self, d: Path) -> None:
        self.pronostia_dir = d
        self.statusBar().showMessage(f"PRONOSTIA 轴承文件夹：{d}")

    # ---------------------------------------------------------------- 拖出导出
    def make_drag_out_file(self, table) -> Path | None:            # noqa: ANN001
        """把表格内容写成临时 CSV，供"拖出即导出"使用。返回文件路径或 None。"""

        import tempfile
        from datetime import datetime

        if table.rowCount() == 0:
            QMessageBox.information(self, "没有可导出的内容", "请先做一次诊断，结果表里有数据后才能拖出。")
            return None
        rows: list[list[str]] = []
        headers = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
        for r in range(table.rowCount()):
            row = []
            for c in range(table.columnCount()):
                item = table.item(r, c)
                row.append(item.text() if item is not None else "")
            rows.append(row)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"拖出导出_诊断结果_{stamp}.csv"
        target = Path(tempfile.gettempdir()) / name
        try:
            with target.open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(headers)
                w.writerows(rows)
        except OSError:
            # 系统临时目录不可写时退到软件自己的 reports 目录（不静默失败）
            target = REPORTS_DIR / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(headers)
                w.writerows(rows)

        self._dragged_files.append(target)
        self.statusBar().showMessage(
            f"已准备拖出文件：{target.name}（{len(rows)} 行）—— 拖到资源管理器或 Excel 即可保存", 8000)
        return target

    def closeEvent(self, event) -> None:                           # noqa: N802, ANN001
        """退出时清理"拖出导出"产生的临时文件。

        不清理的话用户的临时目录会被这些一次性 CSV 堆满 ——
        它们只在拖动过程中有存在意义（资源管理器/Excel 在放下时已经拷贝走了内容）。
        """

        for p in self._dragged_files:
            try:
                if p.exists() and p.parent == Path(__import__("tempfile").gettempdir()):
                    p.unlink()
            except OSError:
                pass
        super().closeEvent(event)


def build_app(argv: list[str] | None = None):
    """构造 QApplication + 主窗口（供 main 与自检共用）。

    如果命令行里带了文件/文件夹（Windows 上把文件拖到 exe 图标就是这种形态），
    启动后自动按拖放路径处理 —— 否则用户拖到 exe 上只会看到程序打开、文件没导入。
    """

    if QApplication.instance() is None:
        # Qt5 默认不会在所有 Windows 缩放设置下自动启用高 DPI；
        # 不设置时，在 125%/150% 屏幕上 16px 字体会按物理像素渲染而显得很小。
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication(argv or [])
    win = MainWindow()

    startup: list[Path] = []
    for arg in (argv or [])[1:]:
        if not arg or arg.startswith("-"):
            continue
        p = Path(arg)
        if p.exists():
            startup.append(p)
    if startup:
        # 等事件循环起来再走统一入口（会建模型、开后台诊断）
        QTimer.singleShot(0, lambda: win.handle_dropped_paths(
            startup, page=win.tabs.currentWidget()))
    return app, win


def main() -> int:
    import sys

    app, win = build_app(sys.argv)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
