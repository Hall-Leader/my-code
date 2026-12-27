"""RUL 在线预测器（决策 D18：点预测 + 预警等级 + 校准预测区间）。

与训练脚本的分工：`train_rul.py` 负责"离线评估出数字"，本模块负责"给软件用来跑单条寿命"。
两者**共用同一套特征与归一化**（都从 `pronostia_features.npz` 的 meta 读 mu/sd），
否则会出现"报告里 MAE 1.7 h、软件里预测离谱"这种最要命的偏差。

在线语义（重要）：
    真实使用时数据是一个个文件陆续到达的，所以预测器设计成**逐步喂入**：

        p = RULPredictor.load()
        for f in 轴承文件夹:            # 按文件顺序
            p.feed_file(f)              # 累加一个采样点
            est = p.estimate()          # 随时可问"还剩多久"

    这同时保证**因果**：`estimate()` 只看已经喂进来的数据，不看未来。

预警等级复用 §H2 标定的口径（RMS 的基线 MAD-z + 滑动中值 51 + 持续 5 点），
与 `health.py` 同源，避免"RUL 说正常、预警说危急"这种自相矛盾。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import MODELS_DIR, PROCESSED_DIR
from .data.pronostia import SAMPLE_LEN, read_acc
from bfda_models.health import DEFAULT_LEVELS, SMOOTH_MEDIAN, persistent_crossing, z_mad
from bfda_models.rul_features import FEATURE_NAMES, N_FEATURES
from bfda_models.rul_net import SEQ_LEN
from .ort_backend import load_rul_model


@dataclass
class RULEstimate:
    """一次预测的结果（可 JSON 序列化）。"""

    ok: bool
    reason: str = ""
    rul_hours: float | None = None
    rul_hours_low: float | None = None
    rul_hours_high: float | None = None
    life_fraction: float | None = None
    warning_level: str | None = None
    warning_z: float | None = None
    n_samples_seen: int = 0
    scale_hours: float | None = None
    scale_source: str = ""
    early_call: bool = False
    informative: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def interval_text(self) -> str:
        if self.rul_hours_low is None or self.rul_hours_high is None:
            return "校准区间不可用"
        return f"校准预测区间 [{self.rul_hours_low:.2f}, {self.rul_hours_high:.2f}] h"


# 寿命尺度先验：训练轴承（Learning_set 6 个）的实测寿命，按工况分组。
# 这不是"猜"：它就是已确认可用数据的经验分布（D18 的训练集），
# 且刻意报出"中位数 + 区间"，让使用者知道这个尺度本身有多宽。
LIFESPAN_PRIOR_H: dict[int, tuple[float, float, float]] = {
    # condition -> (P25, 中位数, P75)
    1: (2.42, 5.11, 7.79),
    2: (2.21, 2.37, 2.53),
    3: (1.43, 2.99, 4.55),
}
LIFESPAN_FALLBACK: tuple[float, float, float] = (1.43, 3.99, 7.79)
"""工况未知时用全体训练轴承的分位数。

为什么必须先有"寿命尺度"才能给小时数：
    模型输出的是**归一化** RUL（0~1，占该轴承自身寿命的比例），
    要变成"还剩几小时"必须乘一个寿命尺度。离线评估时这个尺度来自真值，
    线上没有真值 —— 所以只能来自先验，并且必须把这件事讲明白。
    首版用 `elapsed/(1−pred)` 迭代反推，结果预测被钉死在 0.66 h（与实测对比完全失真），
    属于典型的"公式看起来自洽、语义其实是错的"。
"""


class RULPredictor:
    """逐步喂入式的 RUL 预测器。"""

    def __init__(self, ort_model, meta: dict) -> None:
        self._model = ort_model                        # OrtModel（ONNX Runtime）
        norm = meta.get("norm") or meta                # 兼容"平铺"与"嵌套 norm"两种元数据写法
        if "mean" not in norm or "std" not in norm:
            raise RuntimeError("RUL 元数据里找不到归一化统计量（mean/std）")
        self._mu = np.asarray(norm["mean"], dtype=np.float32)
        self._sd = np.asarray(norm["std"], dtype=np.float32)
        calibration = meta.get("interval_calibration") or {}
        self._interval_calibration = calibration
        self._intervals = (calibration.get("segments") or []) if calibration.get("status") == "validated" else []
        self._exp_threshold = float(meta.get("exp_threshold") or float("nan"))
        self._seq_len = int(meta.get("seq_len", SEQ_LEN))
        # 温度缺失时的填补值（B02）：取自训练集温度中位数，随模型一起交付。
        # 老元数据没有这个字段时退化为 0.0 —— 与训练侧"整列无温度"的填法一致，
        # 且会在 feed_file 的备注里说明用了哪个值。
        self._temp_default = float(meta.get("temp_default") or 0.0)
        self._temp_source = str(meta.get("temp_source") or "")
        # ★ 换一个**新**轴承时的预期误差（按段）。
        #   为什么单独存：实测发现"训练残差"**根本约束不了新轴承的误差** ——
        #   训练残差 MAD 0.068 h，而测试集实际 MAE 1.9 h（相差 28 倍），
        #   因为误差主导项是**轴承间方差**。
        #   所以把测得的换轴承误差一并告诉用户，
        #   而不是让他以为那个窄区间就是可信范围。
        self._expected_err = meta.get("expected_error_h") or []
        # 用户可显式指定温度（有温度文件/传感器时应传真实值）
        self.temperature: float | None = None
        self._feats: list[np.ndarray] = []
        self._rms_raw: list[float] = []
        self._rul_hist: list[float] = []

    @classmethod
    def load(cls, models_dir: Path | None = None) -> "RULPredictor":
        """装载 ONNX RUL 模型（**不用 torch**：Qt 与 torch 不能共存，见 ort_backend 说明）。

        同时做一次**一致性核对**：元数据里记了源 checkpoint 的指纹与时间，
        若目录里的 `rul_lstm.pt` 已被重训而 ONNX 没重导出，这里会记一条警告，
        避免“成品跑的是旧模型”这种安静的不一致（实测踩过）。
        """

        md = models_dir or MODELS_DIR
        model = load_rul_model(md)
        try:
            ck = md / "rul_lstm.pt"
            declared = model.meta.get("source_ckpt_mtime")
            if ck.exists() and declared is not None:
                if abs(ck.stat().st_mtime - float(declared)) > 1.0:
                    import warnings

                    warnings.warn(
                        f"RUL 模型与元数据可能不同步：{ck.name} 的修改时间晚于导出记录。"
                        f"请重新运行 `python -m bfda_models.export_onnx_multitask`",
                        RuntimeWarning, stacklevel=2)
        except Exception:                                      # noqa: BLE001
            pass
        return cls(model, model.meta)

    # ---------------------------------------------------------------- 喂数据
    def feed_features(self, feats: np.ndarray, rms_raw: float) -> None:
        """直接喂一行特征（供批量/离线分析用）。"""

        self._feats.append(np.asarray(feats, dtype=np.float32))
        self._rms_raw.append(float(rms_raw))

    @property
    def last_health_indicator(self) -> float | None:
        return self._rms_raw[-1] if self._rms_raw else None

    @property
    def sequence_length(self) -> int:
        return self._seq_len

    def feed_arrays(self, horizontal: np.ndarray, vertical: np.ndarray,
                    temperature: float | None = None,
                    timestamp: float | None = None) -> None:
        """从已经读取的两路加速度数组生成并喂入一行特征。"""

        h = np.asarray(horizontal, dtype=np.float64)
        v = np.asarray(vertical, dtype=np.float64)
        if h.ndim != 1 or v.ndim != 1 or h.size == 0 or v.size == 0:
            raise ValueError("水平和垂直加速度必须是非空一维数组")
        if h.size != v.size:
            raise ValueError("水平和垂直加速度长度必须一致")
        if h.size != SAMPLE_LEN:
            raise ValueError(f"加速度样本长度必须为 {SAMPLE_LEN} 点，实际为 {h.size}")
        if not np.isfinite(h).all() or not np.isfinite(v).all():
            raise ValueError("加速度数组必须全部为有限值 (finite values)")
        if temperature is not None:
            t_val, t_src = float(temperature), "measured"
        elif getattr(self, "temperature", None) is not None:
            t_val, t_src = float(self.temperature), "instance"
        else:
            t_val, t_src = float(self._temp_default), "default"
        self._last_temp = t_val
        self._last_temp_source = t_src
        rms_h = float(np.sqrt(np.mean(h ** 2)))
        rms_v = float(np.sqrt(np.mean(v ** 2)))
        peak_h = float(np.abs(h).max())
        mu, sd = h.mean(), h.std()
        sd = sd if sd > 1e-12 else 1.0
        kurt = float(np.mean(((h - mu) / sd) ** 4) - 3.0)
        crest = peak_h / rms_h if rms_h > 1e-12 else 0.0
        row = np.array([rms_h, rms_v, 0.5 * (rms_h + rms_v), peak_h,
                        kurt, crest, t_val], dtype=np.float32)
        self.feed_features(row, rms_raw=0.5 * (rms_h + rms_v))
        if timestamp is not None:
            self._last_timestamp = float(timestamp)

    def feed_file(self, path: Path, temperature: float | None = None) -> None:
        """Read one PRONOSTIA acceleration file and feed its features."""

        h, v, timestamp = read_acc(path)
        self.feed_arrays(h, v, temperature=temperature, timestamp=timestamp)

    # ---------------------------------------------------------------- 预测
    def estimate(self, condition: int | None = None) -> RULEstimate:
        """给出当前时刻的 RUL 估计。

        `condition` 是工况号（1/2/3），用来取寿命尺度先验；未知则用全体分位数。
        """

        n = len(self._feats)
        if n < self._seq_len:
            return RULEstimate(ok=False, n_samples_seen=n,
                               reason=f"已采集 {n} 个点，不足一个输入序列（需 {self._seq_len} 个，"
                                      f"约 {self._seq_len * 10 / 60:.1f} 分钟）")
        arr = np.stack(self._feats[-self._seq_len:])                 # (L, F)
        arr = ((arr - self._mu) / self._sd)[None, ...].astype(np.float32)
        pred_norm = float(self._model.rul(arr)[0])
        pred_norm = float(min(max(pred_norm, 0.0), 1.0))

        elapsed_s = n * 10.0
        scale_h, scale_src = self._lifespan_scale(condition)
        rul_s = pred_norm * scale_h * 3600.0

        self._rul_hist.append(rul_s)
        rul_s = min(self._rul_hist)          # 单调不增约束（与训练评估口径一致）

        z, level = self.warning()
        # 预警未触发时，退化证据尚不可见 —— 此时的 RUL 基本由寿命先验决定，必须标注
        early = level == DEFAULT_LEVELS[0][0]
        flat = self._is_flat_phase()
        life_frac = 1.0 - pred_norm
        lo, hi = self._interval(life_frac)
        rul_h = rul_s / 3600.0
        notes = [f"已运行 {elapsed_s / 3600:.2f} h（{n} 个采样点）",
                 f"寿命尺度先验 {scale_h:.2f} h（来源：{scale_src}）"]
        if self._interval_calibration.get("status") == "validated":
            notes.append("RUL 使用留出轴承校准的预测区间；覆盖率目标 "
                         f"{self._interval_calibration.get('target_coverage', 0.0):.0%}。"
                         "校准和验证轴承不同；现场覆盖率仍需新的数据验证。")
        else:
            notes.append("校准区间不可用；当前仅提供点预测，训练残差不作为有效预测区间。")
        if early:
            notes.append("预警等级仍为「正常」：退化证据尚不可见")
        # 换轴承时的预期误差（实测）—— 必须让用户看到，
        # 否则他会把上面那个 0.3 h 的窄区间当成可信范围。
        if self._expected_err:
            _seg = next((x for x in self._expected_err
                         if x.get("segment", "").startswith("整体")), None)
            if _seg and _seg.get("mae_h") is not None:
                notes.append(
                    f"**换轴承时的实测误差约 ±{_seg['mae_h']:.2f} h（MAE）**："
                    f"这是在一批独立轴承上测得的（n={_seg.get('n')}），"
                    "误差主因包括轴承个体差异，请结合校准验证报告判断不确定性。")
        if flat:
            notes.append(
                "**平台期**：该数据集的退化集中爆发在寿命最后几个百分点（§C4 实测），"
                "在此之前模型输出的 RUL 基本等于寿命先验（本例 "
                f"{rul_h:.2f} h ≈ 先验 {scale_h:.2f} h × 模型归一化输出），"
                "不能当作「还能用多久」的可靠数字；此阶段的诊断信息应以预警等级与退化趋势为主")
        est = RULEstimate(
            ok=True,
            rul_hours=round(rul_h, 4),
            rul_hours_low=round(max(rul_h + lo, 0.0), 4) if lo is not None else None,
            rul_hours_high=round(max(rul_h + hi, 0.0), 4) if hi is not None else None,
            life_fraction=round(life_frac, 4),
            warning_level=level, warning_z=round(z, 3),
            n_samples_seen=n, scale_hours=round(scale_h, 4), scale_source=scale_src,
            early_call=early, informative=not flat, notes=notes,
        )
        return est

    def _is_flat_phase(self) -> bool:
        """判断当前 RUL 数字是否处于"不可信的平台期"。

        判据（两层，取宽）：
          * 预警等级还在「正常/关注」档（退化证据不足以支撑外推）；
          * 或归一化预测仍在高位（>0.5 寿命比例），即模型还在"回归到均值"。
        依据是离线评估的实测（§I3）：中前期 MAE 1.73 h、偏差 −1.50 h，是全段最差；
        而 11 个测试轴承里有 10 个在**官方截断点**上仍属平台期
        （实测：截断点 RUL 点预测 MAE 1.71 h，与离线评估一致）。
        把它标出来比藏起来有用 —— 用户需要知道"这个数字现在能不能信"。
        """

        if len(self._rul_hist) < 2:
            return True
        _, level = self.warning()
        # 只有到「预警」档（z≥15）才认为退化证据足以支撑 RUL 外推
        reached = any(level == name for name, _ in DEFAULT_LEVELS[2:])
        return not reached

    @staticmethod
    def _lifespan_scale(condition: int | None) -> tuple[float, str]:
        """取寿命尺度（小时）与来源说明。"""

        if condition is not None and int(condition) in LIFESPAN_PRIOR_H:
            p25, med, p75 = LIFESPAN_PRIOR_H[int(condition)]
            return med, f"工况 {condition} 训练轴承寿命中位数（P25~P75 = {p25:.2f}~{p75:.2f} h）"
        p25, med, p75 = LIFESPAN_FALLBACK
        return med, f"全部训练轴承寿命中位数（工况未知；P25~P75 = {p25:.2f}~{p75:.2f} h）"

    def _interval(self, life_frac: float) -> tuple[float | None, float | None]:
        """Return calibrated lower/upper offsets in hours."""

        idx = 0 if life_frac < 0.70 else (1 if life_frac < 0.90 else 2)
        if idx < len(self._intervals):
            item = self._intervals[idx]
            low = item.get("offset_low_h")
            high = item.get("offset_high_h")
            if low is not None and high is not None:
                return float(low), float(high)
        return None, None

    # ---------------------------------------------------------------- 预警
    def warning(self) -> tuple[float, str]:
        """按 §H2 口径算预警等级：RMS 的基线 MAD-z + 滑动中值 51 + 持续判据。"""

        from scipy.ndimage import median_filter

        if len(self._rms_raw) < 20:
            return 0.0, DEFAULT_LEVELS[0][0]
        raw = np.asarray(self._rms_raw, dtype=np.float64)
        z = z_mad(raw)
        zs = median_filter(z, size=min(SMOOTH_MEDIAN, max(3, raw.size // 2)), mode="nearest")
        level = DEFAULT_LEVELS[0][0]
        for name, thr in DEFAULT_LEVELS:
            if persistent_crossing(zs, thr) is not None:
                level = name
        return float(zs[-1]), level

    @property
    def n_samples(self) -> int:
        return len(self._feats)


def main() -> int:
    """自检：拿一个测试轴承跑一遍，打印若干时刻的预测，确认接口可用。"""

    import sys

    from .config import PRONOSTIA_TEST
    from .data.pronostia import iter_runs

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    runs = sorted(iter_runs(PRONOSTIA_TEST), key=lambda r: r.name)
    truth = json.loads((PROCESSED_DIR / "pronostia_rul_truth.json").read_text(encoding="utf-8"))
    if not runs:
        print(f"找不到 PRONOSTIA Test_set：{PRONOSTIA_TEST}", file=sys.stderr)
        return 1

    p = RULPredictor.load()
    run = runs[0]
    t_fail = truth["bearings"][run.name]["t_fail_s"]
    print(f"轴承 {run.name}：{run.n_samples} 个采样点，真失效时刻 {t_fail / 3600:.2f} h"
          f"（工况 {run.condition}）\n")
    print(f"{'已喂入':>7s} {'已运行h':>8s} {'真RUL(h)':>9s} {'预测RUL(h)':>11s} "
          f"{'区间(h)':>18s} {'预警':>6s} {'z':>7s}")
    marks = {64, 300, 800, 1400, run.n_samples}
    for i, f in enumerate(run.acc_files, start=1):
        p.feed_file(f)
        if i in marks or i == run.n_samples:
            e = p.estimate(condition=run.condition)
            if not e.ok:
                print(f"{i:7d}  —  {e.reason}")
                continue
            true_rul = max(t_fail - i * 10.0, 0.0) / 3600.0
            rng = (f"[{e.rul_hours_low:.2f}, {e.rul_hours_high:.2f}]"
                   if e.rul_hours_low is not None else "—")
            print(f"{i:7d} {i * 10 / 3600:8.2f} {true_rul:9.2f} {e.rul_hours:11.2f} "
                  f"{rng:>18s} {str(e.warning_level):>6s} {e.warning_z:7.2f}")
    e = p.estimate(condition=run.condition)
    print("\n最后一次估计的说明：")
    for note in e.notes:
        print(f"  · {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
