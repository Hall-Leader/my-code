"""RUL 主线的特征与样本构造（决策 D18）。

数据事实（实测）：
    PRONOSTIA 每个 acc 文件 = 2560 点 × 2 通道，每 10 秒采一次 0.1 秒。
    Learning_set 6 个轴承（完整寿命），Test_set 11 个（官方截断），
    Full_Test_Set 11 个（跑到失效，**只用于生成真值**，绝不进训练 —— 见 D18）。

特征口径（因果，逐采样点）：
    `rms_h / rms_v / rms_mean / peak_h / kurt_h / crest_h / temp`
    每个特征只由**当前这一次采集**的 2560 点算出，不跨样本 —— 保证线上算得出来。
    （跨样本的滑动统计量只能用于后续平滑，不能进"特征本身"，否则线上要等一整个窗。）

监督样本构造：
    * 输入序列：连续 `seq_len` 个采样点的特征向量（滚动窗，默认 64 点 ≈ 10.7 分钟）
    * 预测目标：序列**末端**时刻的 RUL，按该轴承总寿命归一化（0~1）
      —— 归一化是必须的：6 个轴承寿命 1.43~7.79 h，不归一则模型只会去拟合长寿命轴承。
    * 步长 `stride`（默认 4）控制样本量：2803 点的轴承可出约 688 个样本。

产出：
    data/processed/pronostia_features.npz   各轴承特征序列（含温度）
    供 train_rul.py 读取。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bfda.config import PROCESSED_DIR
from bfda.data.pronostia import BearingRun, load_acc_times, load_signal_series, read_temp

FEATURE_NAMES = ("rms_h", "rms_v", "rms_mean", "peak_h", "kurt_h", "crest_h", "temp")
N_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True)
class BearingSequence:
    """一个轴承的完整特征序列与元数据。"""

    name: str
    condition: int
    features: np.ndarray      # (T, N_FEATURES) float32
    t_seconds: np.ndarray     # (T,) 每个采样点的时刻
    fail_seconds: float       # 该轴承的失效时刻（真值来源见 D18）

    @property
    def rul_seconds(self) -> np.ndarray:
        return np.maximum(self.fail_seconds - self.t_seconds, 0.0)

    @property
    def rul_norm(self) -> np.ndarray:
        """按总寿命归一化的 RUL（0~1）。"""
        return self.rul_seconds / max(self.fail_seconds, 1e-9)


def _kurtosis_rows(x: np.ndarray) -> np.ndarray:
    """逐行峭度（无偏）。x: (T, L)"""

    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return np.mean(((x - mu) / sd) ** 4, axis=1) - 3.0


def build_sequence(run: BearingRun, fail_seconds: float,
                   max_files: int | None = None) -> BearingSequence:
    """读取一个轴承的全部 acc 文件并计算逐采样点特征。"""

    signals = load_signal_series(run, max_files=max_files)     # (T, 2560, 2)
    horizon = signals[:, :, 0].astype(np.float64)
    vertical = signals[:, :, 1].astype(np.float64)

    rms_h = np.sqrt(np.mean(horizon ** 2, axis=1))
    rms_v = np.sqrt(np.mean(vertical ** 2, axis=1))
    peak_h = np.abs(horizon).max(axis=1)
    kurt_h = _kurtosis_rows(horizon)
    crest_h = peak_h / np.where(rms_h > 1e-12, rms_h, 1.0)

    # 温度：部分轴承没有 temp 文件，缺就用 NaN，后续用该轴承的中位数填补。
    #
    # ★ **必须按时间对齐，不能按下标**（代码自查发现）。
    #   实测：Bearing1_1 有 2803 个 acc 文件（每 10 s 一个）、466 个 temp 文件（每 ~60 s 一个）。
    #   旧写法 `temp[i] = read_temp(temp_files[i])` 把整段温度序列
    #   硬塞给**前 466 个**加速度采样（占 16.6%），其余 83.4% 用中位数填——
    #   等于温度特征几乎没进模型，而填进去的那些还是错位的。
    #   现在按"取不晚于该采样时刻的最近温度"（因果，不用未来信息）。
    temp = np.full(horizon.shape[0], np.nan, dtype=np.float64)
    if run.temp_files:
        t_pairs = []
        for tp in run.temp_files:
            got = read_temp(tp)
            if got is not None:
                t_pairs.append((float(got[0]), float(got[1])))
        if t_pairs:
            t_pairs.sort(key=lambda x: x[0])
            t_src = np.asarray([a for a, _ in t_pairs], dtype=np.float64)
            v_src = np.asarray([b for _, b in t_pairs], dtype=np.float64)
            t_acc = load_acc_times(run, max_files=max_files)
            # searchsorted(side="right")-1 = 最后一个 <= t 的温度采样
            pos = np.searchsorted(t_src, t_acc, side="right") - 1
            valid = np.isfinite(t_acc)
            pos_clip = np.clip(pos, 0, t_src.size - 1)
            temp[valid] = v_src[pos_clip[valid]]
            # 温度记录开始之前的部分用首个温度回填（延续假设）
            temp[valid & (pos < 0)] = v_src[0]

    feats = np.column_stack([rms_h, rms_v, 0.5 * (rms_h + rms_v), peak_h, kurt_h, crest_h, temp])
    feats = feats.astype(np.float32)

    t = np.arange(horizon.shape[0], dtype=np.float64) * 10.0     # 每 10 秒一次
    return BearingSequence(name=run.name, condition=run.condition, features=feats,
                           t_seconds=t, fail_seconds=float(fail_seconds))


def fill_missing(seq: BearingSequence, default_missing: float = 0.0) -> BearingSequence:
    """把温度列里的 NaN 填补。

    ★ **缺失策略必须训练/离线/在线三处一致**（子代理审查发现 P0-3）：
    旧写法对"整列无温度"的轴承填 **0**，而在线路径填 `temp_default`
    （全局中位数约 102 °C）—— 同一种“没温度”在两边得到完全不同的特征。
    现在统一用 `default_missing`（训练集有温度轴承的温度中位数）。
    """

    f = seq.features.copy()
    i = FEATURE_NAMES.index("temp")
    col = f[:, i]
    bad = ~np.isfinite(col)
    if bad.all():
        f[:, i] = float(default_missing)
    elif bad.any():
        # 部分缺失（中间有断点）用该轴承自己的中位数更合理（它本身有链可依）
        f[bad, i] = float(np.nanmedian(col))
    return BearingSequence(seq.name, seq.condition, f, seq.t_seconds, seq.fail_seconds)


@dataclass
class Sequences:
    """样本构造用的滚动窗集合。"""

    x: np.ndarray            # (N, seq_len, N_FEATURES)
    y: np.ndarray            # (N,) 归一化 RUL
    y_seconds: np.ndarray    # (N,) 秒
    bearing: np.ndarray      # (N,) 轴承名
    end_index: np.ndarray    # (N,) 序列末端在原始序列里的下标


def make_sequences(seqs: list[BearingSequence], seq_len: int = 64,
                   stride: int = 4) -> Sequences:
    xs, ys, ysec, bea, eidx = [], [], [], [], []
    for s in seqs:
        for end in range(seq_len - 1, s.features.shape[0], stride):
            xs.append(s.features[end - seq_len + 1:end + 1])
            ys.append(s.rul_norm[end])
            ysec.append(s.rul_seconds[end])
            bea.append(s.name)
            eidx.append(end)
    return Sequences(
        x=np.stack(xs).astype(np.float32),
        y=np.asarray(ys, dtype=np.float32),
        y_seconds=np.asarray(ysec, dtype=np.float32),
        bearing=np.asarray(bea),
        end_index=np.asarray(eidx, dtype=np.int64),
    )


def feature_normalizer(seqs: list[BearingSequence]) -> tuple[np.ndarray, np.ndarray]:
    """特征标准化统计量（**只用训练轴承**算）。"""

    allf = np.concatenate([s.features for s in seqs], axis=0)
    mu = allf.mean(axis=0)
    sd = allf.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return mu.astype(np.float32), sd.astype(np.float32)


def normalize(seq: BearingSequence, mu: np.ndarray, sd: np.ndarray) -> BearingSequence:
    return BearingSequence(seq.name, seq.condition,
                           ((seq.features - mu) / sd).astype(np.float32),
                           seq.t_seconds, seq.fail_seconds)


def main() -> int:
    """构建并落盘 Learning_set 的特征序列（供训练脚本复用，避免重复读 3.5 GB CSV）。"""

    import json
    import sys

    from bfda.config import PRONOSTIA_LEARNING, PRONOSTIA_TEST

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from bfda.data.pronostia import iter_runs

    truth_path = PROCESSED_DIR / "pronostia_rul_truth.json"
    if not truth_path.exists():
        print(f"缺少真值文件 {truth_path}，先跑 scripts/build_rul_truth.py", file=sys.stderr)
        return 1
    truth = json.loads(truth_path.read_text(encoding="utf-8"))["bearings"]

    learning = sorted(iter_runs(PRONOSTIA_LEARNING), key=lambda r: r.name)
    print(f"Learning_set {len(learning)} 个轴承（训练用）")
    store: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}

    # ★ 先算**全局温度中位数**（只用真有温度的轴承），
    #   作为"整列无温度"轴承的统一填补值（P0-3）。
    #   训练/离线/在线三处必须用同一个数，否则同一个“无温度”在三处
    #   得到三种不同的特征分布。
    _temp_pool: list[np.ndarray] = []
    for _run in learning:
        _seq = build_sequence(_run, _run.n_samples * 10.0)
        _col = _seq.features[:, FEATURE_NAMES.index("temp")]
        _fin = _col[np.isfinite(_col)]
        if _fin.size:
            _temp_pool.append(_fin)
    TEMP_DEFAULT = float(np.median(np.concatenate(_temp_pool))) if _temp_pool else 0.0
    print(f"温度缺失填补值（训练集有温度轴承的中位数）：{TEMP_DEFAULT:.2f} °C")

    for run in learning:
        # 训练轴承的失效时刻 = 它自己的最后一个采样点（它跑到了失效）
        fail = run.n_samples * 10.0
        seq = fill_missing(build_sequence(run, fail), default_missing=TEMP_DEFAULT)
        store[f"{run.name}__features"] = seq.features
        store[f"{run.name}__t"] = seq.t_seconds.astype(np.float32)
        meta[run.name] = {"condition": run.condition, "n_samples": run.n_samples,
                          "fail_seconds": fail, "source": "learning"}
        print(f"  {run.name}: {seq.features.shape} 特征，寿命 {fail/3600:.2f} h")

    # 测试轴承：特征用 Test_set 的截断输入，真值来自 Full_Test_Set（D18）
    test_runs = sorted(iter_runs(PRONOSTIA_TEST), key=lambda r: r.name)
    print(f"Test_set {len(test_runs)} 个轴承（评估用，真值取自 Full_Test_Set）")
    for run in test_runs:
        tv = truth.get(run.name)
        if tv is None:
            print(f"  !! {run.name} 缺真值，跳过", file=sys.stderr)
            continue
        seq = fill_missing(build_sequence(run, float(tv["t_fail_s"])),
                           default_missing=TEMP_DEFAULT)
        store[f"{run.name}__features"] = seq.features
        store[f"{run.name}__t"] = seq.t_seconds.astype(np.float32)
        meta[run.name] = {"condition": run.condition, "n_samples": run.n_samples,
                          "fail_seconds": float(tv["t_fail_s"]),
                          "rul_at_cut_s": float(tv["rul_at_cut_s"]), "source": "test"}
        print(f"  {run.name}: {seq.features.shape} 特征，截断 {run.n_samples*10/3600:.2f} h，"
              f"真失效 {tv['t_fail_h']:.2f} h")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / "pronostia_features.npz", **store)
    (PROCESSED_DIR / "pronostia_features_meta.json").write_text(
        json.dumps({"feature_names": list(FEATURE_NAMES), "bearings": meta,
                    "temp_default_c": round(TEMP_DEFAULT, 4)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{PROCESSED_DIR / 'pronostia_features.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
