"""打包产物自检：`BearingFaultDiagnosis.exe --selfcheck`。

用途：在**目标机**（没装 Python 的 Win10/11）上验证"解压即用"是否成立。
它按真实使用链路走一遍，每步都打印可读结论：

    1. 资源定位     —— 模型 / 推理元数据 / 数据集清单是否都在包里
    2. ONNX Runtime —— 能否装载会话（这一步能证实 Qt↔ORT 顺序处理正确）
    3. 诊断推理     —— 双头 CNN + 手工特征 RF 两条路径都出结论
    4. 输入合理性   —— 转速越界时确实给出警告（不是永远说"没问题"）
    5. 寿命预测     —— RUL 模型装载与一次前向
    6. 界面构造     —— 六个页签能建起来（离屏，不弹窗）
    7. 报告导出     —— .docx 能生成

**为什么要有它**：验收条件是"对方解压就能用"，而这件事只有**在目标机上真的跑一遍**
才算被验证过。开发者机器上有源码树、有 venv，掩盖问题的可能性太大。

在窗口版 exe 里运行没有控制台输出，所以本模块把结果**同时**写成
`selfcheck_report.txt`（放在 exe 同级目录），方便把结果发回来。
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        exe = Path(sys.executable).resolve().parent
        for cand in (exe / "_internal", exe):
            if (cand / "models").exists():
                return cand
        return exe
    return Path(__file__).resolve().parents[2]


def _report_candidates(base: Path) -> list[Path]:
    """按"能写"的优先级列出报告落盘目录。

    顺序：用户指定 > %LOCALAPPDATA% > 当前目录 > exe 同级目录。
    exe 同级只在解压到用户目录时可用（Program Files 下普通用户无权限）。
    """

    import os
    import tempfile

    out: list[Path] = []
    env = os.environ.get("BFDA_REPORT_DIR")
    if env:
        out.append(Path(env))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        out.append(Path(local) / "BearingFaultDiagnosis")
    try:
        out.append(Path(tempfile.gettempdir()) / "BearingFaultDiagnosis")
    except Exception:                                          # noqa: BLE001
        pass
    out.append(Path.cwd())
    out.append(_report_dir(base))
    # 去重但保持顺序
    seen, uniq = set(), []
    for d in out:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    return uniq


def _report_dir(base: Path) -> Path:
    """自检报告的落盘目录。

    打包后：exe 所在目录（用户能看到、方便发回来）。
    源码运行时：项目根目录（不要写到项目外）。
    """

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return base


def run(to_console: bool = True) -> int:
    """执行自检，返回 0 表示全部通过。"""

    base = _base_dir()
    os.environ.setdefault("BFDA_HOME", str(base))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    for cand in (base, base / "_internal", base.parent / "src"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))

    lines: list[str] = []
    ok = True

    def say(msg: str = "") -> None:
        lines.append(msg)
        if to_console:
            try:
                print(msg)
            except Exception:                                  # noqa: BLE001
                pass

    def step(name: str, fn) -> bool:                            # noqa: ANN001
        nonlocal ok
        try:
            detail = fn()
            say(f"[PASS] {name}" + (f"  —— {detail}" if detail else ""))
            return True
        except Exception as exc:                                # noqa: BLE001
            ok = False
            say(f"[FAIL] {name}  —— {type(exc).__name__}: {exc}")
            for ln in traceback.format_exc().splitlines()[-4:]:
                say("        " + ln)
            return False

    say("=" * 70)
    say(" 轴承故障诊断与寿命预测系统 —— 运行环境自检")
    say("=" * 70)
    say(f" 可执行文件: {sys.executable}")
    say(f" 资源目录  : {base}")
    say(f" Python    : {sys.version.split()[0]}  (打包内置，目标机无需另装)")
    say(f" 冻结打包  : {getattr(sys, 'frozen', False)}")

    # 环境快照**必须用 try 包住**：自检的用途就是"环境不对时把问题讲清楚"，
    # 所以任何一项取不到都不能中断（首版把 import onnxruntime 放在最前面，
    # ORT 一坏自检什么也看不到 —— 自检反而成了第一个牺牲品）。
    try:
        from .config import describe_paths
        say(" --- 路径解析 ---")
        for line in describe_paths().splitlines():
            say(" " + line)
    except Exception as exc:                                    # noqa: BLE001
        say(f" [WARN] 路径解析信息采集失败：{type(exc).__name__}: {exc}")
    say("")

    # 1 -----------------------------------------------------------------
    def _resources() -> str:
        need = ["cnn1d_multitask.onnx", "diagnosis_onnx_meta.json",
                "diagnosis_rf.joblib", "handcrafted_features.json",
                "rul_lstm.onnx", "rul_onnx_meta.json"]
        models = base / "models"
        missing = [n for n in need if not (models / n).exists()]
        if missing:
            raise FileNotFoundError(f"缺少模型文件 {missing}（查找目录 {models}）")
        manifest = base / "data" / "processed" / "dataset_manifest.json"
        if not manifest.exists():
            raise FileNotFoundError(f"缺少数据集清单 {manifest}")
        size = sum((models / n).stat().st_size for n in need)
        # 概率校准文件是**可选**的（缺失时推理退化为 T=1，不能算故障），
        # 但发布包里应当带上；这里把它写进回执，缺了能一眼看出来。
        cal_txt = "；未带概率校准文件（置信度按原始 softmax，可能过度自信）"
        cal = models / "diagnosis_calibration.json"
        if cal.exists():
            try:
                c = json.loads(cal.read_text(encoding="utf-8"))
                cal_txt = (f"；概率校准 T_cnn={c.get('cnn_temperature')} /"
                           f" T_rf={c.get('rf_temperature')}")
            except (OSError, ValueError):
                # 只接"文件读不了 / JSON 不合法"；代码 bug（如 NameError）必须冒泡，
                # 否则会被这里误报成"文件损坏"，反而掩盖真问题（本轮实测踩过）。
                cal_txt = "；概率校准文件损坏（推理会退化为未校准）"
        return f"模型 {len(need)} 个（{size / 1024:.0f} KB）+ 数据集清单就位{cal_txt}"

    step("资源定位（模型 / 元数据 / 清单）", _resources)

    # 2 -----------------------------------------------------------------
    ort_version = None

    def _ort() -> str:
        nonlocal ort_version
        import onnxruntime as ort
        # ★ 必须防止"打包时把构建期桩收进来"这类事故：桩的 __version__ 是 0.0.0-stub，
        #   而且没有真正的 InferenceSession（一调用就抛 RuntimeError）。
        #   首版就是桩被打进包，推理全废而自检"看起来在跑"（见决策记录 §J19）。
        if "stub" in str(getattr(ort, "__version__", "")).lower() or not hasattr(ort, "get_available_providers"):
            raise RuntimeError(
                f"打包进来的是 onnxruntime 的**构建期桩**（版本 {getattr(ort, '__version__', '?')}），"
                "不是真库。请在 spec 的 excludes 里保留 \"onnxruntime\" 后重新打包")
        ort_version = ort.__version__
        s = ort.InferenceSession(str(base / "models" / "cnn1d_multitask.onnx"),
                                 providers=["CPUExecutionProvider"])
        outs = [o.name for o in s.get_outputs()]
        return f"ONNX Runtime {ort.__version__}，会话已建，输出 {outs}"

    step("ONNX Runtime 装载（验证 Qt↔ORT 顺序、且不是桩）", _ort)

    # 2b ----------------------------------------------------------------
    def _deps() -> str:
        """关键运行时依赖是否都在包里。

        `joblib` 这条是**成品实测暴露**的：它没进包时 `Diagnostician.load()` 直接抛
        ModuleNotFoundError，而且连带「绘制波形」「一键计算特征」也崩
        —— 那两个动作内部要访问 `self.win.diag`。
        所以把这个检查放在最前面，让同类问题在自检里就暴露，不必等用户点按钮。
        """

        import joblib
        import sklearn

        return f"joblib {joblib.__version__}，scikit-learn {sklearn.__version__}"

    step("关键依赖（joblib / scikit-learn，手工特征 RF 需要）", _deps)

    # 2c ----------------------------------------------------------------
    def _scope() -> str:
        """范围断言：训练池**只**来自驱动端 DE 通道。

        "不用风扇端"是明确的项目决定，但决定只写在文档里不够 ——
        只要有人改错目录、或误把风扇端文件塞进清单，模型就会在**另一种测点**上训练，
        而各项指标看起来仍然正常。所以把这条做成自检项，每次启动都核对。
        """

        import json as _json
        from pathlib import Path as _P

        from .config import PROCESSED_DIR

        mf = PROCESSED_DIR / "dataset_manifest.json"
        if not mf.exists():
            raise FileNotFoundError(f"找不到数据集清单：{mf}")
        man = _json.loads(mf.read_text(encoding="utf-8"))
        recs = man["records"]

        allowed = ("12k Drive End Bearing Fault Data", "Normal Baseline")
        bad: list[str] = []
        for r in recs:
            # ⚠️ 必须核 **path** 而不是 rel：清单里的 rel 是**相对各子集根**的
            #   （如 `Ball/0007/B007_1.mat`），拿它判"在哪个子集"必然误判 ——
            #   首版就是这么写的，被本断言当场抓出来。
            p = str(r.get("path", "")).replace("\\", "/")
            if "Fan End" in p:
                bad.append(f"{r['rel']}（风扇端 FE）")
            elif not any(a in p for a in allowed):
                bad.append(f"{r['rel']}（{p}）")
        if bad:
            raise AssertionError(
                f"训练池里有 {len(bad)} 条非驱动端记录，例如 {bad[:3]}；"
                "本项目只使用驱动端 DE 通道（外加正常基线），请重建清单")

        return (f"{len(recs)} 条记录全部落在「12k 驱动端」与「正常基线」两个目录下；"
                f"风扇端（FE）0 条 ⇒ 符合「仅驱动端 DE」的范围约定")

    step("范围断言（只使用驱动端 DE，不含风扇端 FE）", _scope)

    # 2d ----------------------------------------------------------------
    def _excel() -> str:
        """Excel 输入链路：**就地造一个 xlsx 读回来**。

        为什么自检里要做这件事：`openpyxl` 被打进 PYZ，本地能读不等于 frozen 能读；
        而 Excel 读取失败的后果是"用户拖进 xlsx 什么都没发生"。
        这里造一个最小文件，把"能不能读、采样率对不对、列取对没有"一次验完。
        """

        import tempfile
        from pathlib import Path as _P

        import numpy as np
        import openpyxl

        from .data.excel_io import read_excel_signal

        tmp = _P(tempfile.mkdtemp(prefix="bfda_xlsx_"))
        f = tmp / "probe.xlsx"
        n, fs = 8000, 12_000
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "数据"
        ws.append(["时间（s）", "DE 振动（g）", "FE 振动（g）"])
        t = np.arange(n) / fs
        de = 0.1 * np.sin(2 * np.pi * 100 * t)          # RMS≈0.0707
        fe = 0.2 * np.cos(2 * np.pi * 50 * t)           # RMS≈0.1414
        for i in range(n):
            ws.append([float(t[i]), float(de[i]), float(fe[i])])
        ws2 = wb.create_sheet("说明")
        ws2.append(["实测转速 RPM", "1796 rpm（载荷 0 HP）"])
        wb.save(f)

        s = read_excel_signal(f)
        rms = float(np.sqrt((s.signal ** 2).mean()))
        if abs(s.fs - fs) > 1:
            raise AssertionError(f"采样率还原错误：读到 {s.fs:.1f}，应为 {fs}")
        if abs(rms - 0.0707) > 0.01:
            raise AssertionError(
                f"取错列：取到的信号 RMS={rms:.4f}，DE 应为 0.0707、FE 为 0.1414")
        if s.rpm != 1796:
            raise AssertionError(f"转速未从「说明」表读出：{s.rpm}")
        if not any("忽略 FE" in x for x in s.notes):
            raise AssertionError("检测到 FE 列但没有给出忽略提示")
        import shutil as _sh
        _sh.rmtree(tmp, ignore_errors=True)
        return (f"openpyxl {openpyxl.__version__}；{n} 点 xlsx 读出 "
                f"{s.fs:.0f} Hz / {s.rpm:.0f} rpm / {s.channel} 通道（列名容错与 FE 提示均正常）")

    step("Excel（.xlsx）输入链路（openpyxl 打包 + 列名解析 + 采样率）", _excel)

    # 2e ----------------------------------------------------------------
    def _csv() -> str:
        """CSV 输入链路：**就地造一个 csv 读回来**。

        为什么自检里也要做：CSV 只依赖标准库，但"打包后中文编码、分隔符识别、
        表头前说明行是否还能解析"必须在 exe 里自证；
        失败后果同样是"用户拖进 CSV 什么都没发生"。
        """

        import tempfile
        from pathlib import Path as _P

        import numpy as np

        from .data.excel_io import read_csv_signal

        tmp = _P(tempfile.mkdtemp(prefix="bfda_csv_"))
        f = tmp / "probe.csv"
        n, fs = 8000, 12_000
        t = np.arange(n) / fs
        de = 0.1 * np.sin(2 * np.pi * 100 * t)          # RMS≈0.0707
        with f.open("w", encoding="utf-8", newline="") as fh:
            fh.write("采样率,12000 Hz\n转速,1796 rpm\nDE 振动（g）\n")
            fh.writelines(f"{v:.9g}\n" for v in de)

        s = read_csv_signal(f)
        rms = float(np.sqrt((s.signal ** 2).mean()))
        if abs(s.fs - fs) > 1:
            raise AssertionError(f"采样率还原错误：读到 {s.fs:.1f}，应为 {fs}")
        if abs(rms - 0.0707) > 0.01:
            raise AssertionError(f"取错列：取到的信号 RMS={rms:.4f}，DE 应为 0.0707")
        if s.rpm != 1796:
            raise AssertionError(f"转速未从表头前的说明行读出：{s.rpm}")
        if "CSV" not in s.kind_label:
            raise AssertionError(f"来源标签未标为 CSV：{s.kind_label}")
        import shutil as _sh
        _sh.rmtree(tmp, ignore_errors=True)
        return (f"{n} 点 csv 读出 {s.fs:.0f} Hz / {s.rpm:.0f} rpm / "
                f"{s.channel} 通道（说明行解析正常）")

    step("CSV（.csv）输入链路（编码 / 分隔符 / 表头前说明行）", _csv)

    # 3 -----------------------------------------------------------------
    import numpy as np
    rng = np.random.default_rng(20261014)
    fs = 12_000

    res_holder: dict = {}

    def _diagnosis() -> str:
        from bfda.inference import Diagnostician
        d = Diagnostician.load()
        # 用一段带冲击的合成信号，至少保证链路能跑通（识别正确性由测试报告保证）
        t = np.arange(fs * 10) / fs
        base_sig = 0.14 * rng.standard_normal(t.size)
        for k in range(30):
            i = int(k * fs / 100.0)
            base_sig[i:i + 40] += 0.6 * np.exp(-np.arange(40) / 8.0)
        res = d.diagnose_signal(base_sig.astype(np.float32), 1796.0, source="合成信号")
        res_holder["res"] = res
        return (f"类型 {res.verdict.get('state')}（CNN {res.cnn.get('state_top1')} / "
                f"手工 {res.handcrafted.get('state_top1')}），"
                f"置信度 {res.cnn.get('state_confidence')}，窗口 {res.n_windows}")

    step("诊断推理（双头 CNN + 手工特征 RF）", _diagnosis)

    # 4 -----------------------------------------------------------------
    def _guard() -> str:
        from bfda.inference import Diagnostician
        d = Diagnostician.load()
        sig = 0.2 * rng.standard_normal(fs * 3).astype(np.float32)
        # ★ 这一步测的是**转速**，所以采样率必须显式给成"已确认的 12 kHz"。
        #   否则会同时触发「采样率未确认」的硬警告（审查 #1 新加的），
        #   把"转速正常"和"采样率未知"两件事混在一起，断言就没意义了。
        r_bad = d.diagnose_signal(sig, 3000.0, source="越界转速",
                                 fs=12_000.0, fs_source="自检构造")
        if not any("转速" in w for w in r_bad.warnings):
            raise AssertionError("喂入 3000 rpm 却没给出转速警告 —— 输入合理性检查失效")
        r_ok = d.diagnose_signal(sig, 1796.0, source="正常转速",
                                 fs=12_000.0, fs_source="自检构造")
        if r_ok.warnings:
            raise AssertionError(f"1796 rpm 不该报警，却报了 {r_ok.warnings}")
        # 反向断言：采样率未确认时**必须**警告（审查 #1 的核心行为）
        r_nofs = d.diagnose_signal(sig, 1796.0, source="无采样率")
        if not any("采样率未确认" in w for w in r_nofs.warnings):
            raise AssertionError("采样率未确认却没警告 —— 审查 #1 的修复失效了")
        if "适用" in str(r_nofs.verdict.get("applicability", "")).split("，")[0]:
            raise AssertionError(f"采样率未确认却报「适用」：{r_nofs.verdict.get('applicability')}")
        return f"3000 rpm 报警「{r_bad.warnings[0][:28]}…」，1796 rpm 无报警"

    step("输入合理性检查", _guard)

    # 5 -----------------------------------------------------------------
    def _rul() -> str:
        from bfda.rul_predictor import RULPredictor
        p = RULPredictor.load()
        for _ in range(80):
            p.feed_features(np.zeros(7, dtype=np.float32), rms_raw=0.5)
        est = p.estimate(condition=1)
        if not est.ok:
            raise AssertionError(f"RUL 未就绪：{est.reason}")
        return (f"RUL {est.rul_hours:.2f} h（{est.interval_text}），"
                f"预警 {est.warning_level}")

    step("寿命预测（RUL 模型装载与前向）", _rul)

    # 6 -----------------------------------------------------------------
    expected_pages = 7      # 数据管理 / 信号可视化 / 故障诊断 / 诊断历史 / 寿命预测 / 模型管理 / 报告导出

    def _gui() -> str:
        from PyQt5.QtWidgets import QApplication
        from bfda.gui.main_window import (
            MainWindow,
            diagnosis_guide_candidates,
            diagnosis_guide_path,
        )
        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
        # ⚠️ 这里踩过两次同一个坑：首版写死"6 页"，
        #    后来写死"页签名字集合"——结果小白优化给页签加了序号（① 导入数据…），
        #    名字一变自检就误报失败。
        #  ⇒ 断言**结构**，不断言**文案**：文案属于产品决策，会随可用性调整而变；
        #    结构（页数、主流程是否有序号、模型管理是否作为维护页独立）才是契约。
        if len(names) != 7:
            raise AssertionError(f"应有 7 个页签，实际 {len(names)} 个：{names}")
        numbered = [n for n in names if n[:1] in "①②③④⑤⑥"]
        if len(numbered) != 6:
            raise AssertionError(
                f"主流程页签应有 6 个带序号（①②③④⑤⑥），实际 {len(numbered)} 个：{names}")
        if not any("模型" in n for n in names):
            raise AssertionError(f"缺少模型管理页；实际 {names}")
        # 关键字仍要覆盖到：改文案可以，但别把功能页删了
        for kw in ("诊断", "历史", "寿命", "报告", "数据", "波形"):
            if not any(kw in n for n in names):
                raise AssertionError(f"缺少含「{kw}」的页签；实际 {names}")

        # ★ 结论卡片的白话层也要在这里验一次：
        #   它是**函数内延迟导入**、且自检的其他步骤都不会碰它，
        #   所以如果打包漏了 `bfda.gui.plain`，自检会全绿而用户一点诊断就崩。
        from bfda.gui.plain import verdict_verdict

        class _FakeResult:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        card = verdict_verdict(_FakeResult(
            warnings=[], verdict={"state": "OR", "size": "0.007 in",
                                  "state_confidence": 0.91}))
        if card["icon"] != "\u26a0\ufe0f" or "外圈" not in card["headline"]:
            raise AssertionError(f"结论卡片渲染异常：{card}")
        if not card.get("advice"):
            raise AssertionError("结论卡片缺少建议文案")
        win.model_page.refresh()

        # 原理图是交付包内独立资源；按钮找不到文件时必须由自检提前暴露，
        # 而不是等用户点了没反应才发现漏打包。
        guide = diagnosis_guide_path()
        if guide is None or not guide.is_file():
            raise AssertionError(
                "未找到 docs/diagnosis-guide.html；已检查："
                + "；".join(str(p) for p in diagnosis_guide_candidates()))
        link_text = win.link_guide.text()
        if "诊断原理" not in link_text or "href" not in link_text:
            raise AssertionError(f"原理图超链接文案异常：{link_text!r}")
        # 真点一次：把打开动作换成探针，验证 linkActivated → 处理器 → 资源路径
        # 整条链路，而不是只检查控件存在。
        import bfda.gui.main_window as mw

        opened: list[Path] = []
        original_open = mw.open_local_document
        mw.open_local_document = lambda p: (opened.append(Path(p)), "selfcheck")[1]
        try:
            win.link_guide.linkActivated.emit("open-diagnosis-guide")
        finally:
            mw.open_local_document = original_open
        if not opened or opened[0] != guide:
            raise AssertionError(f"原理图超链接未触达打开逻辑：{opened!r}")
        return (f"{len(names)} 个页签：" + "、".join(names)
                + "；结论卡片（白话层）渲染正常"
                + f"；诊断原理图超链接可点击（{guide.stat().st_size / 1024:.0f} KB）")

    step(f"界面构造（{expected_pages} 页，离屏）", _gui)

    # 7 -----------------------------------------------------------------
    def _report() -> str:
        from bfda.gui.report import build_report
        out = _report_dir(base) / "selfcheck_report.docx"
        res = res_holder.get("res")
        p = build_report(out, title="自检报告", author="selfcheck",
                         results=[res] if res else [], rul=None)
        size = p.stat().st_size
        p.unlink(missing_ok=True)
        return f".docx 生成成功（{size / 1024:.1f} KB）"

    step("报告导出（.docx）", _report)

    # 结果 ---------------------------------------------------------------
    say("")
    say("=" * 70)
    if ok:
        say(" 结论：全部通过 —— 本机可正常运行本软件（解压即用成立）")
        say(" 说明：以上验证的是「运行环境与链路完整性」。模型的识别精度")
        say("       由开发机上的评估报告给出，见 reports/ 目录。")
    else:
        say(" 结论：存在失败项，请把本文件内容发回以便定位")
    say("=" * 70)

    # 窗口版 exe 没有控制台，**报告就是唯一输出**，所以必须确认它真的写出来了。
    # 审查 #5：原来固定写 exe 同级目录（装在 Program Files 下普通用户无权限），
    # 且写失败只打印一句、退出码仍按自检结果给 0 —— 操作员什么都拿不到却看到"成功"。
    write_err = None
    written = None
    for cand in _report_candidates(base):
        try:
            cand.mkdir(parents=True, exist_ok=True)
            out_txt = cand / "selfcheck_report.txt"
            out_txt.write_text("\n".join(lines), encoding="utf-8")
            written = out_txt
            break
        except Exception as exc:                                # noqa: BLE001
            write_err = f"{type(exc).__name__}: {exc}"
    if written is not None:
        say(f"\n本报告已写入：{written}")
    else:
        say(f"\n（写自检报告失败：{write_err}）")
        say("  注意：报告写不出来时无法把结果带走，按失败处理。")
        ok = False

    return 0 if ok else 1


def main() -> int:
    return run(to_console=True)


if __name__ == "__main__":
    raise SystemExit(main())
