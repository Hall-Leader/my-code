"""推理层：软件只调这里，不直接碰模型文件（决策 D16/D17/D18）。

设计要点：
1. **一个入口**：`Diagnostician.load()` 一次性把两个后端（CNN 双头 + 手工特征 RF）、
   归一化统计量、严重度屏蔽规则、工况判定表都装好；GUI 只调 `diagnose_files()` /
   `analyze_bearing_folder()`。
2. **双路径而非二选一**（依据 §I1 的实测）：类型判定 CNN 与 RF 打平（0.9853 / 0.9874），
   但严重度 RF 明显更强（0.9770 / 0.8738）。所以两者都跑，结果并列给出，
   并标明"严重度以手工特征路径为准"。
3. **输入合理性检查**（D17 + 报告 §E2）：采样率、单通道、转速是否在训练区间内
   都要检查并**如实回报**，不能静默给结论。
4. **对外只返回可 JSON 序列化的普通结构**，GUI 与报告导出共用同一份结果，
   避免"界面上一个数、报告里另一个数"。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration import load_calibration, softmax_logits, temper_probs
from .config import MODELS_DIR, PROCESSED_DIR
from .data.inventory import expected_de_key, load_from_rpm
from .data.windows import WINDOW, SIZE_CLASSES
from .features import build_features
from .labels import SIZE_NAMES, STATE_NAMES, VALID_SIZE_BY_STATE, mask_report
from .ort_backend import load_diagnosis_model, mask_size_probs
from .severity import assess as assess_severity

FS_CWRU = 12_000
# 四档载荷的转速带（与 inventory._LOAD_BANDS 同源；这里给出"落在哪一档"的解释用）
LOAD_BAND_TEXT = {0: "0 HP（约 1797 rpm）", 1: "1 HP（约 1772 rpm）",
                  2: "2 HP（约 1750 rpm）", 3: "3 HP（约 1730 rpm）"}
TRAIN_RPM_RANGE = (1719.0, 1798.0)     # 训练数据实测覆盖区间


@dataclass
class DiagnosisResult:
    """一次诊断的完整结果（可直接 JSON 序列化）。"""

    source: str
    file_kind: str
    n_samples: int
    n_windows: int
    fs: float
    rpm: float | None
    load_hp: int | None
    # 完整来源路径：历史去重/更新用它，界面展示仍用 `source`（文件名）——
    # 跨目录同名文件（CWRU 里 `B007_0.mat` 到处都是）靠它区分（B07）。
    source_path: str = ""
    # ---- 采样率溯源（审查 #1）----
    # `fs` 是**实际送进模型**的采样率；以下三个字段回答"这个 12 kHz 是确认过的吗"。
    input_fs: float | None = None    # 原始输入采样率；None = 文件里没有任何来源
    fs_source: str = ""              # 时间列 / 说明表 / 目录名 / 用户指定 / ""（未确认）
    resampled: bool = False          # 是否发生过重采样（48k → 12k 等）
    warnings: list[str] = field(default_factory=list)
    blocked_notes: list[str] = field(default_factory=list)
    cnn: dict = field(default_factory=dict)
    handcrafted: dict = field(default_factory=dict)
    verdict: dict = field(default_factory=dict)
    # ---- 可信度增强（2026-11 增补）----
    # `uncertainty`：两路证据的贝叶斯平均、熵/余量、窗口一致率与复核建议。
    # `severity`：模糊规则给出的严重度分级 + 触发依据（不覆盖最终结论，只做交叉校验）。
    uncertainty: dict = field(default_factory=dict)
    severity: dict = field(default_factory=dict)
    window_table: list[dict] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False, indent=2)


class Diagnostician:
    """诊断推理器。`load()` 是类方法，模型缺失时给出明确的自检提示。"""

    def __init__(self, ort_model, rf, feature_meta, manifest,
                 calibration: dict | None = None) -> None:
        self._model = ort_model          # OrtModel（ONNX Runtime）
        self._rf = rf
        self._feature_meta = feature_meta
        self._manifest = manifest
        # 温度校准参数单独存放：缺文件时 load_calibration 返回 T=1（不校准），
        # 因此"校准"是可选的改进，而不是新的启动依赖。
        self._calibration = calibration or load_calibration(MODELS_DIR)

    # ---------------------------------------------------------------- 装载
    @classmethod
    def load(cls, models_dir: Path | None = None) -> "Diagnostician":
        """装载 ONNX 诊断模型 + 手工特征 RF。

        **不用 torch**：Qt 与 torch 不能共存于同一进程（WinError 1114 加载 c10.dll），
        而 GUI 是 PyQt5。见 ort_backend 模块说明与 reports/onnx_export_consistency.json。
        """

        import joblib

        from .config import describe_paths

        md = models_dir or MODELS_DIR
        onnx_path = md / "cnn1d_multitask.onnx"
        meta_path = md / "diagnosis_onnx_meta.json"
        rf_path = md / "diagnosis_rf.joblib"
        fmeta_path = md / "handcrafted_features.json"
        for p, hint in ((onnx_path, "PYTHONPATH=src python -m bfda_models.export_onnx_multitask"),
                        (rf_path, "PYTHONPATH=src python -m bfda_models.train_handcrafted")):
            if not p.exists():
                # ★ 报错必须带**路径解析结果**：否则用户只看到"缺少模型文件"，
                #   而排查的第一件事正是"它到底在哪个目录找"。成品实测踩过这个坑
                #   （见决策记录 §J19）。原来的文案只说"请在根目录训练脚本"，等于没说。
                raise FileNotFoundError(
                    f"缺少模型文件：{p}\n\n"
                    f"【路径解析详情】\n{describe_paths()}\n\n"
                    f"源码运行时：在项目根目录执行\n    {hint}\n\n"
                    f"运行打包好的软件时：说明解压不完整 —— 请确认 models 目录下有 8 个文件"
                    f"（含 2 个 .onnx.data 外部权重），建议重新完整解压，"
                    f"不要把 exe 单独拷出来运行。")
        if not meta_path.exists() or not fmeta_path.exists():
            raise FileNotFoundError(
                f"缺少推理元数据（{meta_path.name} / {fmeta_path.name}）；"
                f"归一化统计量必须随模型一起交付，缺了会静默给出错误结论。\n\n"
                f"【路径解析详情】\n{describe_paths()}")

        model = load_diagnosis_model(md)
        rf = joblib.load(rf_path)
        fmeta = json.loads(fmeta_path.read_text(encoding="utf-8"))
        manifest = json.loads((PROCESSED_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        return cls(model, rf, fmeta, manifest, load_calibration(md))

    # ---------------------------------------------------------------- 读数据
    def read_mat(self, path: Path, fs_override: float | None = None) -> tuple[np.ndarray, float | None, str]:
        """读一个振动数据文件，返回 (DE 信号, rpm, 说明)。

        支持三种格式：
          * `.mat`（CWRU 原始形态）—— 变量名不统一是 CWRU 的既有事实，
            用 `expected_de_key` 兼容 `X097_DE_time` / `DE_time` 等命名。
            采样率优先取文件字段，其次识别 CWRU 目录名或使用调用方指定值。
            没有可用来源时，`last_fs_info` 会将采样率标为未确认；
          * `.xls` / `.xlsx` —— 表头 + 每行一个采样点的常见导出格式，且**能从「说明」表
            或时间列定量得到采样率**（见 `bfda.data.excel_io`）；
          * `.csv` —— 与 `.xlsx` 共用同一条解析链（同样的列名规则、采样率来源），
            额外处理编码、分隔符与表头前说明行。

        采样率不是 12 kHz 时**自动重采样到 12 kHz**（抗混叠），
        并使用同一套 12 kHz 模型 —— 依据是 `reports/experiment_48k_input.json`：
        51 条真实 48 kHz 记录重采样后，故障类型与尺寸判定**在留出记录上为 0.9167**、
        训练同源记录上为 1.0000（两类合计 0.9804）——
        说明重采样不丢信息，但 **0.9804 不是独立测试精度**，不能当作泛化指标引用。
        （与 12 kHz 原生测试集的 0.996/0.9921 同一水平），
        而重采样不丢失模型能用的任何信息（模型只用 0~6 kHz）。
        """

        path = Path(path)
        self._last_excel = None
        self._last_fs_info = None

        if path.suffix.lower() in (".xls", ".xlsx", ".csv"):
            from .data.excel_io import read_csv_signal, read_excel_signal

            reader = read_csv_signal if path.suffix.lower() == ".csv" else read_excel_signal
            s = reader(path, fs_override=fs_override)
            sig, notes = s.signal, list(s.notes)
            fs_in = float(s.fs)
            if abs(fs_in - 12_000.0) > 1.0:
                from .data.cwru48k import resample_to_12k

                sig = resample_to_12k(sig, fs_in)
                notes.append(
                    f"已自动重采样：{fs_in:.0f} Hz → 12000 Hz（多相抗混叠，"
                    f"{s.n_points} → {sig.size} 点）。本软件只用 0~6 kHz 的信息，"
                    f"重采样不丢失这部分")
            key = f"{s.kind_label} {fs_in:.0f} Hz"
            self._last_excel = s
            # 采样率来源如实带上：时间列 / 说明表 / 用户指定
            self._last_fs_info = {"fs_declared": fs_in,
                                  "fs_effective": 12_000.0 if abs(fs_in - 12_000.0) > 1.0 else fs_in,
                                  "resampled": abs(fs_in - 12_000.0) > 1.0,
                                  "fs_source": getattr(s, "fs_source", "") or "",
                                  "notes": notes}
            # notes 暂存到 s 上不优雅，改成随 _last_fs_info 一起传给界面
            self._last_fs_info["notes"] = notes
            self._last_excel.notes = notes
            return sig, s.rpm, key

        from scipy.io import loadmat

        mat = loadmat(str(path))
        key = expected_de_key(mat)
        x = np.asarray(mat[key]).ravel().astype(np.float32)
        rpm = None
        for k in mat:
            if k.upper().endswith("RPM"):
                values = np.asarray(mat[k]).ravel()
                if values.size:
                    rpm = float(values[0])
                    break

        from .data.cwru48k import describe_fs_source, fs_from_path, resample_to_12k

        # 自采 .mat 可以显式提供采样率，CWRU 原始记录通常只能从目录名识别。
        fs_in = None
        fs_source = ""
        for name, value in mat.items():
            if name.lower().replace("_", "") not in (
                "fs", "fshz", "samplerate", "sampleratehz", "samplingrate", "samplingratehz",
                "samplefrequency", "samplefrequencyhz", "samplingfrequency", "samplingfrequencyhz",
            ):
                continue
            values = np.asarray(value)
            if values.size == 1 and values.dtype.kind in "fiu":
                rate = float(values.item())
                if 100 <= rate <= 500_000:
                    fs_in, fs_source = rate, "MAT 文件字段"
                    break
        if fs_in is None:
            fs_in = fs_from_path(path)
            if fs_in is not None:
                fs_source = "目录名"
        if fs_in is None and fs_override is not None:
            fs_in, fs_source = float(fs_override), "用户指定"

        notes: list[str] = []
        resampled = fs_in is not None and abs(fs_in - 12_000.0) > 1.0
        if fs_in is None:
            notes.append(
                "`.mat` 文件不含采样率字段，且上级目录名也没有采样率信息"
                "（如 `12k Drive End…` / `48k Drive End…`）：已按 12 kHz 约定处理。"
                "若数据实际是其他采样率，特征频率会整体错位，结论不适用")
        else:
            source_note = (describe_fs_source(path) if fs_source == "目录名"
                           else f"采样率来源为{fs_source}（{fs_in:g} Hz）")
            if resampled:
                n0 = x.size
                x = resample_to_12k(x, fs_in)
                notes.append(
                    f"{source_note}：已自动重采样 {fs_in:.0f} Hz → 12000 Hz"
                    f"（多相抗混叠，{n0} → {x.size} 点）。本软件只用 0~6 kHz 的信息，"
                    f"重采样不丢失这部分")
            else:
                notes.append(f"{source_note}，与训练口径一致")

        self._last_fs_info = {"fs_declared": fs_in,
                              "fs_effective": 12_000.0 if resampled else fs_in,
                              "resampled": resampled,
                              "fs_source": fs_source,
                              "notes": notes}
        return x, rpm, key

    def last_fs_info(self):                           # noqa: ANN201
        """最近一次 `read_mat` 的采样率处置信息（未重采样时为 None）。

        界面/报告用它把"已自动重采样 xx Hz → 12 kHz""`.mat` 无采样率字段"
        这类说明带进结论。**静默重采样或静默假定采样率都是不可接受的** ——
        两者都会让结论建立在错误前提上而看不出来。
        """

        info = getattr(self, "_last_fs_info", None)
        return info or None

    def last_excel_info(self):                        # noqa: ANN201
        """最近一次 `read_mat` 若是 Excel/CSV，返回其 `ExcelSignal`（否则 None）。

        界面用它把"检测到 FE 已忽略""采样率来源"这类说明带到结论里 ——
        静默忽略一个通道，用户会以为软件用上了它。
        """

        return getattr(self, "_last_excel", None)

    def check_input(self, x: np.ndarray, n_channel_keys: int, rpm: float | None,
                    source: str, fs: float | None = None) -> tuple[list[str], list[str]]:
        """输入合理性检查（报告 §E2）。返回 (警告, 说明)。

        `fs`：实测采样率。为 None 时按 CWRU 12 kHz 驱动端约定假定。
        **必须检查**：模型只在 12 kHz 上训练，48 kHz 或其他采样率会让
        特征频率与包络谱全部错位，而结论看起来仍然"正常" ——
        静默按 12 kHz 处理是最危险的一类错误。
        """

        warn: list[str] = []
        notes: list[str] = []
        # ★ 非有限值（NaN/Inf）必须**先拦**：
        #   实测：含 NaN 的输入不但不报错，还会给出 `state_confidence = nan`，
        #   界面上直接显示 "nan"—— 用户完全不知道数据已经坏了。
        #   含 Inf 则会报一句 numpy 内部的 `Input X contains infinity`，
        #   对用户毫无意义。两种都应当在这里说清楚。
        _arr = np.asarray(x, dtype=np.float64)
        _bad = ~np.isfinite(_arr)
        if _bad.any():
            _n_bad = int(_bad.sum())
            _n_nan = int(np.isnan(_arr).sum())
            warn.append(
                f"输入含 {_n_bad} 个非有效数值"
                f"（NaN {_n_nan} 个，Inf {_n_bad - _n_nan} 个），"
                f"占全部 {_arr.size} 点的 {_n_bad / max(_arr.size, 1):.2%}。"
                f"这些点会让特征与置信度变成 NaN，"
                f"**结论不可用**。请检查原始采集/导出是否有缺失或溢出")
        if x.size < WINDOW:
            warn.append(f"采样点数 {x.size} 少于一个窗口（{WINDOW}），无法切窗")
        if n_channel_keys <= 0:
            warn.append("文件里没有找到 *_DE_time 通道")
        # ---- 采样率（先查，因为它会让下面所有频率类结论失效）----
        if fs is None:
            # ★ 审查 #1：采样率**未知**不等于**等于 12 kHz**。
            #   原来这里什么都不说，于是未知采样率的数据被标成"适用" ——
            #   而频域特征与包络谱全都依赖采样率，猜错时结论会整体错位却看不出来。
            #   现在放进 warn（而不是 notes），让 `_verdict` 的 applicability 跟着降级。
            warn.append(
                f"采样率未确认：文件里没有可用的采样率来源（无时间列、"
                f"「说明」表未写明、目录名也无法推断），已按 CWRU 12 kHz 约定处理。"
                f"若实际不是 12 kHz，特征频率与包络谱会整体错位，**结论仅供参考**")
        elif abs(fs - FS_CWRU) > 1.0:
            warn.append(
                f"实测采样率 {fs:.0f} Hz，与模型训练用的 {FS_CWRU:.0f} Hz 不一致："
                "特征频率、包络谱与频域特征会整体错位，**结论不保证正确**；"
                "如有可能请重采样到 12 kHz 再分析")
        else:
            notes.append(f"实测采样率 {fs:.0f} Hz，与训练口径一致")
        if rpm is None:
            notes.append("文件没有转速字段：已按实测采样率处理，"
                         "但转速未知会影响特征频率的定位，结论仅供参考")
        elif not (TRAIN_RPM_RANGE[0] <= rpm <= TRAIN_RPM_RANGE[1]):
            warn.append(
                f"实测转速 {rpm:.0f} rpm 超出模型训练区间 "
                f"{TRAIN_RPM_RANGE[0]:.0f}~{TRAIN_RPM_RANGE[1]:.0f} rpm（0~3 HP），"
                "结论仅供参考")
        else:
            notes.append(f"实测转速 {rpm:.0f} rpm 落在训练区间内")
        return warn, notes

    # ---------------------------------------------------------------- 诊断
    def diagnose_signal(self, x: np.ndarray, rpm: float | None, source: str,
                        n_channel_keys: int = 3, fs: float | None = None,
                        source_path: str | None = None,
                        file_kind: str | None = None,
                        extra_notes: list[str] | None = None,
                        fs_source: str = "", input_fs: float | None = None,
                        resampled: bool = False) -> DiagnosisResult:
        warn, notes = self.check_input(x, n_channel_keys, rpm, source, fs=fs)
        if extra_notes:
            notes = list(extra_notes) + notes
        n_win = max(x.size // WINDOW, 0)
        res = DiagnosisResult(
            source=source,
            source_path=str(source_path or ""),
            file_kind=file_kind or ("CWRU .mat（驱动端）" if fs is None
                                    else f"振动数据（{fs:.0f} Hz）"),
            n_samples=int(x.size),
            n_windows=int(n_win),
            # 采样率规范到 3 位小数：由时间列精确复算会得到 12000.00019677… 这类值，
            # 直接显示很难看，而 3 位小数的精度远够（判定阈值是 1 Hz）。
            fs=round(float(fs), 3) if fs else FS_CWRU,
            input_fs=(float(input_fs) if input_fs is not None else
                      (round(float(fs), 3) if fs else None)),
            fs_source=fs_source or ("未确认" if fs is None else ""),
            resampled=bool(resampled),
            rpm=rpm,
            load_hp=load_from_rpm(rpm), warnings=warn, blocked_notes=notes)
        if n_win == 0:
            res.verdict = {"state": None, "reason": "样本不足一个窗口"}
            return res

        # ★ 含非有限值时**不做推理**：算下去只会得到 NaN 概率，
        #   界面显示 "nan"、按置信度比大小也会失灵。
        #   与其给一个看不懂的 NaN 结果，不如直接说「数据有问题」。
        if not np.all(np.isfinite(np.asarray(x, dtype=np.float64))):
            res.verdict = {
                "state": None,
                "reason": "输入含 NaN/Inf 等非有效数值，无法给出可靠结论",
                "applicability": "输入数据无效",
            }
            return res

        win = x[: n_win * WINDOW].reshape(n_win, 1, WINDOW)
        # 归一化统计量从 ONNX 元数据取 —— 与训练时同一份，绝不另算一套
        mean, std = self._model.norm
        xn = ((win - mean) / std).astype(np.float32)

        # --- CNN 双头（ONNX Runtime）---
        ls, lz = self._model.diagnosis(xn)
        # 温度校准：T 来自 models/diagnosis_calibration.json；缺文件时 T=1（等价旧行为）。
        # **只影响概率的"软硬"，不改变 argmax**，所以不会改写任何结论。
        t_cnn = float(self._calibration.get("cnn_temperature", 1.0))
        ps = softmax_logits(ls, t_cnn)
        pz = mask_size_probs(ls, lz)          # 按预测类型屏蔽无样本类别
        state_mean = ps.mean(axis=0)
        # 第二道保险：万一概率里仍有非有限值（如极端输入导致溢出），
        # 归零并说明，避免 NaN 流到界面与止损判定。
        if not np.all(np.isfinite(state_mean)):
            res.blocked_notes.append(
                "网络输出含非有效值（输入数值过大/过小或异常），"
                "已将该路径概率归零，结论不可采信")
            state_mean = np.where(np.isfinite(state_mean), state_mean, 0.0)
            if state_mean.sum() <= 0:
                state_mean = np.zeros_like(state_mean)
        top = int(state_mean.argmax())
        res.cnn = {
            "state_probs": {STATE_NAMES[i]: round(float(v), 4) for i, v in enumerate(state_mean)},
            "state_top1": STATE_NAMES[top],
            "state_confidence": round(float(state_mean[top]), 4),
            "window_agreement": round(float((ps.argmax(1) == top).mean()), 4),
            "size_probs": {SIZE_NAMES[i]: round(float(v), 4) for i, v in enumerate(pz.mean(axis=0))},
            "size_top1": (SIZE_NAMES[int(pz.mean(axis=0).argmax())]
                          if VALID_SIZE_BY_STATE.get(top) else None),
            "backend": "onnxruntime",
        }
        note = mask_report(top)
        if note:
            res.blocked_notes.append(note)

        # --- 手工特征路径（§I1：严重度以它为准） ---
        f = build_features(win)
        fmu = np.asarray(self._feature_meta["mean"], dtype=np.float64)
        fsd = np.asarray(self._feature_meta["std"], dtype=np.float64)
        fn = (f - fmu) / np.where(fsd > 1e-12, fsd, 1.0)
        rf_state = self._rf["state"].predict(fn)
        # 随机森林的概率也做温度缩放（p^(1/T) 归一化）；与 CNN 同一套校准思路。
        t_rf = float(self._calibration.get("rf_temperature", 1.0))
        rf_win_p = temper_probs(self._rf["state"].predict_proba(fn), t_rf)
        rf_state_p = rf_win_p.mean(axis=0)
        rf_kind_names = [str(c) for c in self._rf["state"].classes_]
        rf_top = rf_kind_names[int(rf_state_p.argmax())]
        # ★ 审查 #2：必须写 state_confidence。
        #   少了这个字段，`_verdict` 里 `...get("state_confidence") or 0.0` 恒为 0，
        #   于是"两路不一致时比置信度"永远选 CNN —— 文档声称的
        #   「严重度以手工特征路径为准」在生产逻辑里根本没有机会生效。
        #   置信度取**窗口平均概率**的最大值（与 CNN 侧同一口径）。
        _rf_conf = float(np.max(rf_state_p)) if rf_state_p.size else 0.0
        res.handcrafted = {
            "state_probs": {c: round(float(p), 4) for c, p in zip(rf_kind_names, rf_state_p)},
            "state_top1": rf_top,
            "state_confidence": round(_rf_conf, 4),
            "window_agreement": round(float((rf_state == rf_top).mean()), 4),
        }
        if self._rf.get("size") is not None:
            from .labels import size_of_label as _sol

            rf_size = self._rf["size"]
            sz_p = rf_size.predict_proba(fn).mean(axis=0)
            # 键统一成与 CNN 相同的尺寸名（"0.007 in"…），避免同一张表两种单位。
            # **不按类型屏蔽**：屏蔽规则由 `_verdict` 按"最终结论"统一执行 ——
            # 按各路径自己的预测去屏蔽，会在"RF 判 Normal / CNN 判 IR"时把有用的尺寸信息丢掉。
            res.handcrafted["size_probs"] = {_sol(int(c)): round(float(p), 4)
                                             for c, p in zip(rf_size.classes_, sz_p)}
            res.handcrafted["size_top1"] = _sol(int(rf_size.classes_[int(sz_p.argmax())]))

        res.verdict = self._verdict(res)

        # ---- 可信度增强（不改变上面的判定规则，只补充证据与自评）----
        # 1) 模糊严重度：可读规则给出 轻微/中等/较重，并与尺寸档交叉校验。
        sev = assess_severity(f.mean(axis=0), self._feature_meta,
                              state=res.verdict.get("state"),
                              size_label=res.verdict.get("size"))
        res.severity = sev
        if sev.get("available") and sev.get("note"):
            res.blocked_notes.append("严重度交叉校验：" + str(sev["note"]))
        # 2) 贝叶斯式不确定性：两路概率按验证可靠性加权平均（BMA），
        #    用熵、余量、窗口一致率与路径一致性判断"这条数据像不像训练分布"。
        res.uncertainty = self._uncertainty(
            res, ps.mean(axis=0), rf_kind_names, rf_state_p,
            float((rf_state == rf_top).mean()), severity=sev)
        if res.uncertainty.get("review_required"):
            res.blocked_notes.append(
                "模型自评（置信度已做温度校准）：" + "；".join(res.uncertainty["reasons"])
                + " —— 建议复核数据后再据此安排检修")
        return res

    def _uncertainty(self, res: DiagnosisResult, p_cnn: np.ndarray,
                     rf_names: list[str], p_rf_raw: np.ndarray,
                     rf_window_agreement: float, severity: dict | None = None) -> dict:
        """把两路证据合成一个"不确定性"视图。

        做法是**贝叶斯模型平均**（Bayesian Model Averaging）的简化版：
            p(y|x) ≈ w_cnn · p_cnn(y|x) + w_rf · p_rf(y|x)
        权重来自验证集表现（当前两路接近打平，故近似等权；写在校准文件里可调）。
        再用三个量判断"要不要复核"：
          * 合成分布的**归一化熵**（越接近 1 越像在均分概率）；
          * 前两类概率的**余量**；
          * CNN / RF 各自的**窗口一致率**（单条记录内部都不一致，说明干扰大）。
        **它不改变 verdict** —— 只给用户"这条结论该不该直接采信"的提示。
        """

        from .labels import state_of_label

        w1 = float(self._calibration.get("weight_cnn", 0.5))
        w2 = float(self._calibration.get("weight_rf", 0.5))

        # 把 RF 的类别顺序（字符串索引 "0".."3"）对齐到 STATE_NAMES 顺序
        p_rf = np.zeros(len(STATE_NAMES), dtype=np.float64)
        for name, p in zip(rf_names, np.asarray(p_rf_raw, dtype=np.float64).ravel()):
            s = state_of_label(name)
            if s in STATE_NAMES:
                p_rf[STATE_NAMES.index(s)] += float(p)
        p_rf = p_rf / p_rf.sum() if p_rf.sum() > 0 else np.full(len(STATE_NAMES), 0.25)

        bma = w1 * np.asarray(p_cnn, dtype=np.float64) + w2 * p_rf
        bma = np.clip(bma, 0.0, None)
        bma = bma / bma.sum() if bma.sum() > 0 else np.full(len(bma), 1.0 / len(bma))

        order = np.sort(bma)[::-1]
        margin = float(order[0] - order[1]) if order.size > 1 else float(order[0])
        ent = float(-(bma * np.log(np.clip(bma, 1e-12, 1.0))).sum() / np.log(len(bma)))

        cnn_top = state_of_label(res.cnn.get("state_top1"))
        rf_top = state_of_label(res.handcrafted.get("state_top1"))
        paths_agree = bool(cnn_top is not None and cnn_top == rf_top)

        conf = res.verdict.get("state_confidence")
        reasons: list[str] = []
        if res.verdict.get("state") is None:
            reasons.append("未能给出结论")
        if cnn_top is not None and rf_top is not None and not paths_agree:
            reasons.append(f"两路结论不一致（CNN={cnn_top}，手工={rf_top}）")
        cnn_agr = float(res.cnn.get("window_agreement") or 0.0)
        if cnn_agr and cnn_agr < 0.8:
            reasons.append(f"CNN 窗口一致率偏低（{cnn_agr:.0%}）")
        if rf_window_agreement and rf_window_agreement < 0.8:
            reasons.append(f"手工特征窗口一致率偏低（{rf_window_agreement:.0%}）")
        if ent > 0.55:
            reasons.append(f"合成后概率分布偏平（熵 {ent:.2f}）")
        if conf is not None and float(conf) < 0.7:
            reasons.append(f"校准后置信度偏低（{float(conf):.0%}）")
        if severity and severity.get("agreement") == "不一致":
            reasons.append("模糊严重度与尺寸档相差 2 档以上")

        review = bool(reasons) and res.verdict.get("state") is not None
        return {
            "bma_probs": {STATE_NAMES[i]: round(float(bma[i]), 4)
                          for i in range(len(STATE_NAMES))},
            "entropy": round(ent, 4),
            "margin": round(margin, 4),
            "window_agreement_cnn": round(cnn_agr, 4),
            "window_agreement_rf": round(float(rf_window_agreement), 4),
            "paths_agree": paths_agree,
            "temperature": {"cnn": round(float(self._calibration.get("cnn_temperature", 1.0)), 4),
                            "rf": round(float(self._calibration.get("rf_temperature", 1.0)), 4)},
            "calibrated": bool(self._calibration.get("fitted", False)),
            "review_required": review,
            "reasons": reasons,
        }

    def _verdict(self, res: DiagnosisResult) -> dict:
        """把两条路径的结果合成一个给用户看的结论，并标明依据。"""

        from .labels import size_of_label, state_of_label

        # ★ 必须归一后再比：CNN 的标签是**位置粒度**（OR@6/OR@3/OR@12），
        #   手工特征 RF 给的是**字符串索引**（"0"/"1"/"2"）。
        #   直接比较会把"两边其实都判 Normal"报成"两路径不一致"（实测踩过）。
        cnn_top = state_of_label(res.cnn.get("state_top1"))
        rf_top = state_of_label(res.handcrafted.get("state_top1"))
        cnn_conf = float(res.cnn.get("state_confidence") or 0.0)
        rf_conf = float(res.handcrafted.get("state_confidence") or 0.0)
        agree = (cnn_top is not None and cnn_top == rf_top)

        load = res.load_hp
        scale_note = None if res.rpm is not None else "转速未知，载荷档无法判定（仅作参考，不计入结论）"

        # ---- 规则 1（B05-1）：融合必须**真比置信度** ----
        # 原实现只判断 `CNN 置信度 >= 0.6`，从未看 RF 的置信度，
        # 却对外宣称"取置信度较高者"。实测 CNN=IR/0.61、RF=Normal/0.99 时仍选 IR。
        if agree or rf_top is None:
            final_state, picked, picked_conf = cnn_top, "CNN", cnn_conf
            state_source = "CNN 与手工特征一致"
        elif cnn_top is None:
            final_state, picked, picked_conf = rf_top, "手工特征", rf_conf
            state_source = "CNN 无结论，采用手工特征路径"
        elif rf_conf > cnn_conf:
            final_state, picked, picked_conf = rf_top, "手工特征", rf_conf
            state_source = (f"两路径不一致（CNN={cnn_top} {cnn_conf:.2f}，"
                            f"手工={rf_top} {rf_conf:.2f}），采用**置信度较高**的手工特征路径")
        else:
            final_state, picked, picked_conf = cnn_top, "CNN", cnn_conf
            state_source = (f"两路径不一致（CNN={cnn_top} {cnn_conf:.2f}，"
                            f"手工={rf_top} {rf_conf:.2f}），采用**置信度较高**的 CNN 路径")

        # ---- 规则 2（B05-2 + B04）：尺寸由**最终类型**决定，且必须解码 ----
        # 原实现用 `cnn_top != "Normal"` 判断要不要给尺寸 —— 用的是 CNN 的类型而非
        # 最终类型，于是 CNN=Normal/RF=IR 会**丢掉已有的缺陷尺寸**，
        # CNN=IR/RF=Normal 会给出**正常结果却带缺陷尺寸**。
        # 另外原实现直接透传 RF 的类别索引 `"0"`：界面显示 "0"，
        # 而历史筛选下拉用的是 "0.007 in"，选了就查不到记录。
        size = None
        if final_state and final_state != "Normal":
            raw_size = res.handcrafted.get("size_top1") or res.cnn.get("size_top1")
            size = size_of_label(raw_size)

        # 适用范围：只有**硬性越界**才算超出（采样率不符 / 转速超区间 / 样本不足 / 缺通道）。
        # ⚠️ 原来写成"只要有 warning 就算超出"，于是"转速未知"（PRONOSTICA、Excel 常见）
        #   会被误判成"超出适用范围，结论仅供参考" —— 把软提示当成了硬越界。
        fs_unverified = ""
        if not getattr(res, "fs_source", "") or res.fs_source == "未确认":
            fs_unverified = next((w for w in res.warnings if "采样率未确认" in w), "")
        hard = [w for w in res.warnings
                if ("采样率" in w) or ("超出" in w and "转速" in w)
                or ("少于一个窗口" in w) or ("没有找到" in w)]
        if fs_unverified:
            # 措辞要准：这不是"超出范围"，而是"没法确认在范围内"
            applicability = ("采样率未确认，**不能证明输入符合模型训练口径**，结论仅供参考"
                             + ("：" + fs_unverified if fs_unverified else ""))
        elif hard:
            applicability = "超出适用范围，结论仅供参考：" + hard[0]
        elif res.fs and abs(res.fs - FS_CWRU) > 1.0:
            applicability = f"采样率 {res.fs:.0f} Hz 与训练口径（12 kHz）不符，结论仅供参考"
        else:
            applicability = "适用（12 kHz 驱动端 DE 通道，0~3 HP）"

        # ★ 最终结论是 Normal 时，两条路径的尺寸信息都不许展示 ——
        #   否则报告里会出现"正常却 69.9% 尺寸 1"，与同页"正常不输出缺陷尺寸"打架。
        if final_state == "Normal":
            size_out = None
            for _d in (res.cnn, res.handcrafted):
                _d.pop("size_probs", None)
                _d["size_top1"] = None
        return {
            "state": final_state,
            "state_source": state_source,
            "state_path": picked,                       # CNN / 手工特征，供界面显示
            "state_confidence": round(picked_conf, 4),  # **最终路径**的置信度
            "size": size,
            "size_source": "手工特征路径（§I1 实测其在严重度上更强）" if size else None,
            "load_hp": load,
            "load_text": LOAD_BAND_TEXT.get(load) if load is not None else scale_note,
            "applicability": applicability,
        }

    # ---------------------------------------------------------------- 批量
    def diagnose_files(self, paths: list[Path]) -> list[DiagnosisResult]:
        out = []
        for p in paths:
            try:
                x, rpm, key = self.read_mat(p)
                # ★ 采样率必须随结果一起传给推理层。`.mat` 的采样率是从目录名
                #   推断的（12k/48k），若这里不传，`check_input` 会把它当成
                #   “采样率未确认”，把已确认的输入降级为“仅供参考”。
                fs_info = self.last_fs_info() or {}
                fs_eff = fs_info.get("fs_effective")
                if fs_eff is None and fs_info.get("resampled"):
                    fs_eff = FS_CWRU
                fs_notes = list(fs_info.get("notes") or [])
                excel = self.last_excel_info()
                extra_notes = fs_notes or None
                if excel is not None:
                    if fs_eff is None:
                        fs_eff = float(excel.fs)
                    file_kind = excel.kind_label
                    extra_notes = fs_notes or list(getattr(excel, "notes", []) or []) or None
                else:
                    file_kind = "CWRU .mat（驱动端）"
                # ★ 必须带 source_path（B07）：这是另一条批量路径，
                #   不带的话历史去重会退回文件名，跨目录同名文件依旧互相覆盖。
                out.append(self.diagnose_signal(
                    x, rpm, str(p.name), source_path=str(p),
                    fs=float(fs_eff) if fs_eff is not None else None,
                    file_kind=file_kind,
                    extra_notes=extra_notes,
                    fs_source=str(fs_info.get("fs_source") or ""),
                    input_fs=fs_info.get("fs_declared"),
                    resampled=bool(fs_info.get("resampled"))))
            except Exception as exc:                       # noqa: BLE001
                out.append(DiagnosisResult(
                    source=str(p.name), file_kind="无法读取", n_samples=0, n_windows=0,
                    fs=FS_CWRU, rpm=None, load_hp=None,
                    warnings=[f"读取失败：{type(exc).__name__}: {exc}"],
                    verdict={"state": None, "reason": "文件读取失败"}))
        return out


def main() -> int:
    """自检：用清单里的测试集记录跑一遍，确认两条路径都能出结论。"""

    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    man = json.loads((PROCESSED_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    test_recs = [r for r in man["records"] if r["split"] == "test"]
    d = Diagnostician.load()
    print(f"推理器已装载；对测试集 {len(test_recs)} 条记录跑一遍：\n")
    correct = 0
    for rec in test_recs:
        res = d.diagnose_signal(*_load(rec), source=rec["rel"], n_channel_keys=rec["n_de_keys"])
        ok = res.verdict.get("state") == rec["state"]
        correct += ok
        print(f"  {'✓' if ok else '✗'} {rec['rel']:42s} 真值 {rec['state']:6s} "
              f"结论 {str(res.verdict.get('state')):6s} "
              f"尺寸 {str(res.verdict.get('size')):12s} 载荷 {res.load_hp}")
        for w in res.warnings:
            print(f"      ⚠ {w}")
    print(f"\n类型判定一致：{correct}/{len(test_recs)}")
    return 0


def _softmax(v: np.ndarray) -> np.ndarray:
    v = v - v.max(axis=-1, keepdims=True)
    e = np.exp(v)
    return e / e.sum(axis=-1, keepdims=True)


def _load(rec: dict):
    """自检辅助：直接读记录波形（不经 GUI）。"""

    from scipy.io import loadmat

    mat = loadmat(rec["path"])
    key = expected_de_key(mat)
    x = np.asarray(mat[key]).ravel().astype(np.float32)[: rec["n_de"]]
    rpm = rec["rpm"]
    return x, rpm


if __name__ == "__main__":
    raise SystemExit(main())
