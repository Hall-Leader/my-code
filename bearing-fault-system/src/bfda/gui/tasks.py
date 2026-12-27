# -*- coding: utf-8 -*-
"""诊断与 RUL 的**纯计算任务**（不碰任何 Qt 控件，可安全放进 QThread）。

设计要点
--------
1. 任务函数只接受"回调"，不直接引用窗口：
   * `progress(done, total, message)` —— 汇报进度
   * `ask_fs(path_str, message)` —— 需要用户指定采样率时调用（由主线程实现，**阻塞等待**）
   * `should_stop() -> bool` —— 是否已被取消
2. 抛出的异常由调用方（worker）捕获并转成信号，绝不跨线程弹窗。
3. 这里的函数可以被同步调用（测试/无界面场景），行为与线程里一致。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

Progress = Callable[[int, int, str], None]
AskFs = Callable[[str, str], "float | None"]
ShouldStop = Callable[[], bool]


def _noop_progress(done: int, total: int, message: str = "") -> None:
    return None


def _never_stop() -> bool:
    return False


class Skipped(RuntimeError):
    """用户选择跳过这个文件（例如没指定采样率）。"""


def diagnose_one(diag, path: Path, *,
                 fs_choice: dict[str, float] | None = None,
                 ask_fs: AskFs | None = None,
                 fs_override: float | None = None,
                 rpm_override: float | None = None):
    """诊断单个文件。返回 `DiagnosisResult`。

    `fs_choice`：按目录记住的采样率选择（**由主线程维护**，这里只读改写）。
    `ask_fs`：缺采样率时的询问回调；返回 None 表示用户选择跳过。
    """

    from ..data.excel_io import NeedSamplingRate

    try:
        if fs_override is None:
            x, rpm, _key = diag.read_mat(path)
        else:
            x, rpm, _key = diag.read_mat(path, fs_override=fs_override)
    except NeedSamplingRate as exc:
        cached = (fs_choice or {}).get(str(path.parent))
        fs_use = cached
        if fs_use is None:
            if ask_fs is None:
                raise Skipped(f"{path.name}：缺少采样率信息，且当前无法询问用户") from exc
            fs_use = ask_fs(path.name, str(exc))
            if fs_use is None:
                raise Skipped(f"{path.name}：已跳过（未指定采样率）") from exc
            if fs_choice is not None:
                fs_choice[str(path.parent)] = float(fs_use)
        x, rpm, _key = diag.read_mat(path, fs_override=float(fs_use))

    # 采样率处置必须让用户看见（重采样 / 未确认 / FE 被忽略）
    fs_info = diag.last_fs_info() or {}
    info = diag.last_excel_info()
    extra = list(fs_info.get("notes") or [])
    if rpm_override is not None:
        rpm = rpm_override
        extra.append(f"转速由用户填写：{rpm:g} rpm")
    fs_src = str(fs_info.get("fs_source") or "")
    fs_declared = fs_info.get("fs_declared")
    resampled = bool(fs_info.get("resampled"))
    fs_effective = fs_info.get("fs_effective")
    if fs_effective is None:
        fs_effective = 12_000.0 if resampled else None
    # `.mat` 由目录名推断出的采样率同样要传给推理层；否则会被当成
    # “采样率未确认”，把一个已确认的 12 kHz 输入降级成“仅供参考”。
    fs_for_model = float(fs_effective) if fs_effective is not None else None

    if info is not None:
        return diag.diagnose_signal(
            x, rpm, source=path.name,
            fs=float(fs_effective if fs_effective is not None else info.fs),
            source_path=str(path),
            # `kind_label` 是 CSV 支持后加的来源标签；测试替身可能没有该属性，
            # 回退到旧写法，保证替换对象的兼容性。
            file_kind=getattr(info, "kind_label", None)
            or f"Excel「{info.sheet}」（{info.channel} 通道）",
            extra_notes=extra or list(info.notes),
            fs_source=fs_src, input_fs=fs_declared, resampled=resampled)
    return diag.diagnose_signal(
        x, rpm, source=path.name, source_path=str(path),
        fs=fs_for_model,
        file_kind="CWRU .mat（驱动端）",
        extra_notes=extra or None,
        fs_source=fs_src, input_fs=fs_declared, resampled=resampled)


def diagnose_many(diag, paths: list[Path], *,
                  progress: Progress = _noop_progress,
                  ask_fs: AskFs | None = None,
                  should_stop: ShouldStop = _never_stop,
                  fs_choice: dict[str, float] | None = None,
                  fs_overrides: dict[Path, float] | None = None,
                  rpm_choices: dict[Path, float] | None = None) -> dict:
    """批量诊断。返回 {"results": [...], "errors": [(name, msg)], "stopped": bool}。"""

    results, errors = [], []
    rpm_choices = rpm_choices or {}
    fs_overrides = fs_overrides or {}
    total = len(paths)
    stopped = False
    for i, path in enumerate(paths, start=1):
        if should_stop():
            stopped = True
            break
        progress(i, total, path.name)
        try:
            results.append(diagnose_one(diag, path, fs_choice=fs_choice, ask_fs=ask_fs,
                                        fs_override=fs_overrides.get(path),
                                        rpm_override=rpm_choices.get(path)))
        except Skipped:
            continue
        except Exception as exc:                               # noqa: BLE001
            errors.append((path.name, f"{type(exc).__name__}: {exc}"))
    return {"results": results, "errors": errors, "stopped": stopped}


def rul_run(predictor, folder: Path, *, with_rul: bool = True,
            condition: int | None = None,
            progress: Progress = _noop_progress,
            should_stop: ShouldStop = _never_stop) -> dict:
    """跑一个 PRONOSTIA 轴承文件夹，返回健康指标与 RUL 序列。

    温度按**采集时刻**匹配 `temp_*.csv`（决策 §J30 / 审查 #3）——
    这里复刻了原来 RULPage.run 里的逻辑，但不再碰任何控件。
    """

    from ..data.pronostia import read_acc, read_temp

    files = sorted(folder.glob("acc_*.csv"))
    if not files:
        raise FileNotFoundError(f"{folder} 里没有 acc_*.csv")

    # 温度查表（按时间排序）
    temp_lookup = None
    temperature_errors = []
    temp_files = sorted(folder.glob("temp_*.csv"))
    if temp_files:
        pairs = []
        for tp in temp_files:
            try:
                got = read_temp(tp)
            except Exception as exc:                           # noqa: BLE001
                got = None
                temperature_errors.append(f"{tp.name}: {type(exc).__name__}: {exc}")
            if got is None and not any(error.startswith(f"{tp.name}:") for error in temperature_errors):
                temperature_errors.append(f"{tp.name}: invalid or incomplete temperature record")
            if got is not None:
                pairs.append((float(got[0]), float(got[1])))
        if pairs:
            pairs.sort(key=lambda t: t[0])
            temp_lookup = (np.asarray([a for a, _ in pairs]),
                           np.asarray([b for _, b in pairs]))

    if condition is None:
        parts = folder.name.split("_", 1)
        if parts and parts[0].lower().startswith("bearing"):
            try:
                condition = int(parts[0][len("bearing"):])
            except ValueError:
                condition = None

    hi, wz, rul = [], [], []
    temperature_default_count = 0
    estimate = None
    total = len(files)
    processed = 0
    stopped = False
    for i, f in enumerate(files, start=1):
        if should_stop():
            stopped = True
            break
        progress(i, total, f.name)
        tval = None
        h, v, t0 = read_acc(f)
        if temp_lookup is not None:
            try:
                ts, vs = temp_lookup
                pos = int(np.searchsorted(ts, t0, side="right")) - 1
                tval = float(vs[min(max(pos, 0), vs.size - 1)])
            except Exception as exc:                           # noqa: BLE001
                tval = None
                temperature_errors.append(f"{f.name}: {type(exc).__name__}: {exc}")
        predictor.feed_arrays(h, v, temperature=tval, timestamp=t0)
        if tval is None:
            temperature_default_count += 1
        processed += 1
        z, level = predictor.warning()
        hi_value = predictor.last_health_indicator
        if hi_value is not None:
            hi.append(hi_value)
        wz.append(z)
        if with_rul and predictor.n_samples >= predictor.sequence_length:
            e = predictor.estimate(condition=condition)
            rul.append(e.rul_hours if (e.ok and e.rul_hours is not None) else np.nan)
            estimate = e
        elif with_rul:
            rul.append(np.nan)

    return {"hi": hi, "wz": wz, "rul": rul if with_rul else [],
            "estimate": estimate, "n_files": processed,
            "n_processed": processed, "n_total": total,
            "temperature_default_count": temperature_default_count,
            "temperature_source": (
                "default" if temperature_default_count == processed else
                "measured" if temperature_default_count == 0 else "mixed"
            ),
            "temperature_errors": temperature_errors,
            "stopped": stopped}
