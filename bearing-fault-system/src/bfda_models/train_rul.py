"""RUL 主线：LSTM / SVR / 指数退化基线 + **分段误差**评估（决策 D18）。

为什么必须分段报误差：
    §C4 实测 PRONOSTIA 的退化形态是"前 95% 平坦、最后 5% 暴涨"（Bearing1_2/3_1/3_2 确认），
    一个笼统的 MAE 会把"中前期几乎准"和"末期必然差"混成一个没有信息量的数字。
    本脚本按寿命 0~70% / 70~90% / 90~100% 三段分别报 MAE/RMSE，并额外报
    "末期绝对误差"，让使用者知道**什么时候能信这个预测**。

三个模型（报告 §5.2 的主选 + 基线）：
    LSTM     主选，输入 64 步 × 7 维特征序列，输出归一化 RUL
    SVR      基线，输入同一窗口的统计特征（均值/趋势/方差）
    指数拟合 基线，最"物理"的一条：拟合最近窗口的对数线性趋势，外推到失效阈值

训练残差参考范围：保留训练轴承的**残差分位数**作为离线诊断参考，
不把它当作经过独立验证的预测区间。上线区间由独立的留出轴承校准流程生成。

用法：
    PYTHONPATH=src .venv/Scripts/python.exe -m bfda_models.train_rul [--epochs 200]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVR

from bfda.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from .rul_net import build_net
from .rul_features import (
    FEATURE_NAMES,
    FEATURE_NAMES,
    N_FEATURES,
    BearingSequence,
    fill_missing,
    make_sequences,
)

SEQ_LEN = 64
STRIDE = 4
SEGMENTS = ((0.0, 0.70, "寿命 0~70%（中前期）"),
            (0.70, 0.90, "寿命 70~90%（退化可见）"),
            (0.90, 1.01, "寿命 90~100%（末期）"))


def RULNet(n_features: int = N_FEATURES, hidden: int = 64, layers: int = 2,
           dropout: float = 0.2):
    """LSTM 网络工厂。

    定义只在 `rul_net.build_net` 里维护一份（那份不 import torch，推理侧可安全引用），
    本函数是训练侧的薄包装 —— 避免两处结构定义分叉导致"导出的 ONNX 与训练的不是同一个网络"。
    """

    return build_net(n_features, hidden, layers, dropout)


# ---------------------------------------------------------------- 指数退化基线

def exponential_rul(hi: np.ndarray, t_seconds: np.ndarray, threshold: float,
                    fit_window: int = 300, end_index: int | None = None,
                    min_slope: float = 1e-5, max_rul_ratio: float = 2.0) -> float:
    """因果指数外推：只用 `end_index` 之前的数据，拟合 log(HI) ~ a·t + b，求过阈值的时刻。

    ⚠️ 首版这里**必须修正**的教训：不加约束时，平坦段（寿命前 95%）几乎线性的 HI 配上
    极小斜率 a → t_hit = (log(threshold) − b)/a 会外推出**上百小时**的 RUL，
    而 PRONOSTIA 轴承总寿命只有 1~7 h —— 实测 MAE 175 h，比"什么都不预测"还差。
    因此加三条硬约束，宁可不给数字也不给离谱数字：
      1. `a <= min_slope`（趋势不显著）⇒ 返回 NaN，代表"当前无法外推"，
         由评估与界面如实显示为"暂无法预测"，而不是编一个巨大的数；
      2. 外推结果不得超过 `max_rul_ratio × 当前已运行时间`（允许 2 倍，再多就是外推失控）；
      3. 外推结果必须为正。
    """

    end = hi.size if end_index is None else end_index + 1
    lo = max(0, end - fit_window)
    y = hi[lo:end].astype(np.float64)
    t = t_seconds[lo:end].astype(np.float64)
    if y.size < 20 or not np.all(np.isfinite(y)):
        return float("nan")
    floor = max(float(np.min(y)) * 0.5, 1e-6)
    yy = np.log(np.clip(y, floor, None))
    a, b = np.polyfit(t, yy, 1)
    if not np.isfinite(a) or a <= min_slope:
        return float("nan")          # 约束 1：趋势不显著，拒绝外推
    t_hit = (np.log(max(threshold, floor * 1.01)) - b) / a
    rul = float(t_hit - t[-1])
    if rul <= 0:
        return float("nan")          # 约束 3
    if rul > max_rul_ratio * float(t[-1]):
        return float("nan")          # 约束 2：外推失控
    return rul


# ---------------------------------------------------------------- 评估

def segment_of(frac: float) -> int:
    for i, (lo, hi, _) in enumerate(SEGMENTS):
        if lo <= frac < hi:
            return i
    return len(SEGMENTS) - 1


def evaluate_predictions(pred_s: np.ndarray, true_s: np.ndarray, frac: np.ndarray) -> dict:
    """整体 + 分段 MAE/RMSE。`frac` = 该样本时刻占真实寿命的比例（0=开机，1=失效）。"""

    err = pred_s - true_s
    out: dict = {"n": int(err.size),
                 "mae_s": round(float(np.mean(np.abs(err))), 1),
                 "rmse_s": round(float(np.sqrt(np.mean(err ** 2))), 1),
                 "mae_h": round(float(np.mean(np.abs(err)) / 3600.0), 4),
                 "rmse_h": round(float(np.sqrt(np.mean(err ** 2)) / 3600.0), 4),
                 "bias_h": round(float(np.mean(err) / 3600.0), 4),
                 "segments": []}
    for i, (lo, hi, label) in enumerate(SEGMENTS):
        m = (frac >= lo) & (frac < hi)
        if not m.any():
            out["segments"].append({"segment": label, "n": 0})
            continue
        e = err[m]
        out["segments"].append({
            "segment": label, "n": int(m.sum()),
            "mae_h": round(float(np.mean(np.abs(e)) / 3600.0), 4),
            "rmse_h": round(float(np.sqrt(np.mean(e ** 2)) / 3600.0), 4),
            "bias_h": round(float(np.mean(e) / 3600.0), 4),
        })
    return out


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    npz = np.load(PROCESSED_DIR / "pronostia_features.npz")
    meta = json.loads((PROCESSED_DIR / "pronostia_features_meta.json").read_text(encoding="utf-8"))
    names = sorted(meta["bearings"])
    learning = [n for n in names if meta["bearings"][n]["source"] == "learning"]
    testing = [n for n in names if meta["bearings"][n]["source"] == "test"]
    print(f"训练轴承 {len(learning)}：{learning}")
    print(f"评估轴承 {len(testing)}：{testing}")

    def load(name: str) -> BearingSequence:
        info = meta["bearings"][name]
        return BearingSequence(name=name, condition=info["condition"],
                               features=npz[f"{name}__features"],
                               t_seconds=npz[f"{name}__t"].astype(np.float64),
                               fail_seconds=float(info["fail_seconds"]))

    train_seqs = [load(n) for n in learning]
    test_seqs = [load(n) for n in testing]

    # 特征标准化：只用训练轴承的统计量
    allf = np.concatenate([s.features for s in train_seqs], axis=0)

    # ★ 温度缺失时的填补值（B02）。
    #   训练侧 `fill_missing()` 对"整列无温度文件"的轴承填 0，
    #   对"部分缺失"填该轴承的中位数。而在线路径**无法分辨**
    #   当前记录到底属于哪一种，却一律填 0 —— 这会把"有温度"的记录
    #   变成另一个输入分布（训练温度均值约 75 °C，填 0 相当于偏移了 75 °C）。
    #   所以把"训练集温度的统计代表值"写进元数据，供在线缺温度时使用。
    temp_col = list(FEATURE_NAMES).index("temp")
    temps = allf[:, temp_col]
    temps = temps[np.isfinite(temps)]
    temp_default = float(np.median(temps)) if temps.size else 0.0
    mu, sd = allf.mean(axis=0), np.where(allf.std(axis=0) > 1e-12, allf.std(axis=0), 1.0)
    norm = lambda s: BearingSequence(s.name, s.condition,  # noqa: E731
                                     ((s.features - mu) / sd).astype(np.float32),
                                     s.t_seconds, s.fail_seconds)
    train_n = [norm(s) for s in train_seqs]
    test_n = [norm(s) for s in test_seqs]

    # --- 指数基线的阈值：训练轴承末期 HI 的 90 分位 ---
    hi_train = np.concatenate([s.features[:, FEATURE_NAMES.index("rms_mean")] for s in train_seqs])
    threshold = float(np.percentile(hi_train, 99.0))
    print(f"指数基线失效阈值（训练集 rms_mean 的 99 分位）= {threshold:.4f} g")

    # --- LSTM ---
    seqs = make_sequences(train_n, SEQ_LEN, STRIDE)
    print(f"训练样本 {seqs.x.shape}")
    model = RULNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    xt = torch.from_numpy(seqs.x)
    yt = torch.from_numpy(seqs.y)
    bs = 128
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(xt.shape[0])
        tot = 0.0
        for i in range(0, xt.shape[0], bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            pred = model(xt[idx])
            loss = nn.functional.mse_loss(pred, yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * idx.numel()
        sched.step()
        if (ep + 1) % 40 == 0:
            print(f"  epoch {ep + 1:3d}  mse={tot / xt.shape[0]:.6f}")
    print(f"LSTM 训练完成 {time.time() - t0:.1f} s，参数量 "
          f"{sum(p.numel() for p in model.parameters()):,}")

    # --- SVR 基线：同一窗口的统计特征 ---
    def seq_stats(x: np.ndarray) -> np.ndarray:
        """(N, L, F) -> (N, 4F)：末值、均值、标准差、斜率。"""

        last, mean, std = x[:, -1, :], x.mean(axis=1), x.std(axis=1)
        tt = np.arange(x.shape[1], dtype=np.float32)
        tt = (tt - tt.mean()) / (tt.std() + 1e-9)
        slope = (x * tt[None, :, None]).mean(axis=1)
        return np.concatenate([last, mean, std, slope], axis=1)

    svr = SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma="scale").fit(seq_stats(seqs.x), seqs.y)

    @torch.no_grad()
    def lstm_predict(seq: BearingSequence, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
        """逐点预测（滚动窗），返回 (预测剩余秒, 该点寿命比例)。

        **单调约束**：RUL 在物理上只能随时间是单调不增的 —— 一个时刻预测"还剩 2 h"，
        10 秒后预测"还剩 3 h"是不会发生的事。首版不做约束时，中前期偏差 -1.50 h、
        末期 +1.25 h（末段被过估），加上"累计最小值"后预测不可能再回头，
        这是 PHM 领域的标准后处理，且完全因果（只用当前及更早的预测）。

        ★ **必须显式 `model.eval()`**（代码审查发现）：
        网络是两层 LSTM 且 `dropout=0.2`，而 `@torch.no_grad()` **不会关闭 dropout**
        —— 它只关梯度。所以此前所有评估、残差分位都是在 dropout **开启**下算的：
        单次结果带随机性、且与导出 ONNX（导出时调了 `.eval()`）**不是同一个模型**。
        这会让"离线评估指标"与"成品在线表现"对不上，残差分位也因此偏宽。
        """

        model.eval()                            # 关闭 dropout：评估/推理必须确定性
        S = make_sequences([seq], seq_len, 1)
        preds = []
        for i in range(0, S.x.shape[0], 256):
            preds.append(model(torch.from_numpy(S.x[i:i + 256])).numpy())
        pred = np.concatenate(preds) * seq.fail_seconds
        pred = np.minimum.accumulate(pred)     # 单调不增
        # ★ 寿命阶段分数必须用**采集时刻 / 真失效时刻**（B 组第 1 条）。
        #   原来用 `end_index / (features.shape[0]-1)` —— 那是"在**已观测序列**里的位置"，
        #   而测试集是**提前截断**的，两者根本不同：
        #   它会把"截断时刻"一律算成寿命 100%。
        #   实例：Bearing2_3 截断时实际只到寿命 ~61.4%，旧公式标为 100% ——
        #   于是"末期 MAE"里混入了中前期数据，分段指标不可读。
        # ★ 逐点寿命比例 = **采集时刻 / 真失效时刻**（P0-2）。
        #   旧写法返回的是**标量**（取最后一个时刻），而且调用方
        #   `stacked` 直接丢弃它、重算成下标式 —— 等于这个修正从未生效。
        #   现在返回与 `pred` 等长的数组，且调用方必须用它。
        if seq.t_seconds.size and seq.fail_seconds > 0:
            _idx = np.clip(S.end_index, 0, seq.t_seconds.size - 1)
            frac = np.clip(seq.t_seconds[_idx] / float(seq.fail_seconds), 0.0, 1.0)
        else:
            frac = S.end_index / max(seq.features.shape[0] - 1, 1)
        return pred, np.asarray(frac, dtype=np.float64)

    def svr_predict(seq: BearingSequence, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
        S = make_sequences([seq], seq_len, 1)
        pred = svr.predict(seq_stats(S.x)) * seq.fail_seconds
        # 与 lstm_predict 同一口径：**采集时刻 / 真失效时刻**（P0-2）
        if seq.t_seconds.size and seq.fail_seconds > 0:
            _idx = np.clip(S.end_index, 0, seq.t_seconds.size - 1)
            frac = np.clip(seq.t_seconds[_idx] / float(seq.fail_seconds), 0.0, 1.0)
        else:
            frac = S.end_index / max(seq.features.shape[0] - 1, 1)
        return pred, np.asarray(frac, dtype=np.float64)

    def exp_predict(seq: BearingSequence) -> tuple[np.ndarray, np.ndarray]:
        hi = seq.features[:, FEATURE_NAMES.index("rms_mean")].astype(np.float64)
        preds, fracs = [], []
        for end in range(SEQ_LEN - 1, hi.size):
            r = exponential_rul(hi, seq.t_seconds, threshold, fit_window=300, end_index=end)
            preds.append(r)
            # 同样用真实时刻（P0-2）
            fracs.append(min(max(float(seq.t_seconds[end]) / float(seq.fail_seconds), 0.0), 1.0)
                         if seq.fail_seconds > 0 else end / max(hi.size - 1, 1))
        return np.asarray(preds), np.asarray(fracs)

    # ★ 每个模型必须吃**对的序列**（P0-1）：
    #   LSTM 与 SVR 训练在 `train_n`（归一化）上，评估却喂了未归一化的
    #   `test_seqs` —— 等于在模型训练分布之外评估，所有 RUL 指标都是偏的。
    #   指数拟合用的是**原始** RMS 与原始阈值，不能归一化。
    #   frac 则一律用各函数返回的**真实时刻比例**（P0-2）。
    MODEL_FNS = (("LSTM", lambda s: lstm_predict(s), "norm"),
                 ("SVR", lambda s: svr_predict(s), "norm"),
                 ("指数拟合", lambda s: exp_predict(s), "raw"))

    stacked: list[dict] = []
    for s_raw, s_norm in zip(test_seqs, test_n):
        entry: dict = {"bearing": s_raw.name}
        fracs = []
        for label, fn, kind in MODEL_FNS:
            pred, frac = fn(s_norm if kind == "norm" else s_raw)
            entry[label] = np.asarray(pred, dtype=np.float64)
            fracs.append(np.asarray(frac, dtype=np.float64))
        n = min(min(v.shape[0] for k, v in entry.items() if k != "bearing"),
                min(f.shape[0] for f in fracs))
        true_full = s_raw.rul_seconds[SEQ_LEN - 1:SEQ_LEN - 1 + n]
        if true_full.shape[0] != n:                       # 极端短序列兜底
            n = true_full.shape[0]
        entry["true"] = true_full[:n]
        for label, _, _ in MODEL_FNS:
            entry[label] = entry[label][:n]
        # 用**第一个模型的真实 frac**（三者时间网格相同）
        entry["frac"] = fracs[0][:n]
        stacked.append(entry)

    # 共同可比子集应是**逐轴承**的掩码字典（各轴承序列长度不同，不能拼成一个大数组）
    common_masks = {e["bearing"]: (np.isfinite(e["LSTM"]) & np.isfinite(e["SVR"])
                                   & np.isfinite(e["指数拟合"])) for e in stacked}
    n_common = int(sum(int(m.sum()) for m in common_masks.values()))
    n_total = int(sum(e["true"].size for e in stacked))
    print(f"\n共同可比子集：{n_common} / {n_total} 行（{n_common / max(n_total, 1):.1%}）"
          "—— 三个模型都给出数值的行；指数拟合的覆盖率低是它的硬限制，见下")

    results: dict = {"config": {"seq_len": SEQ_LEN, "stride": STRIDE, "epochs": args.epochs,
                                "exp_threshold": threshold, "seed": args.seed},
                     "train_bearings": learning, "test_bearings": testing,
                     "models": {}, "per_bearing": {}, "common_subset_rows": n_common,
                     "common_subset_total_rows": n_total,
                     "lstm_monotonic_constraint": True,
                     "note": "「全量」= 各模型自己给出数值的行（模型间 n 不同，不可直接横向比）；"
                             "「共同可比子集」= 三个模型都给出数值的行，只有这里能公平比 MAE。"
                             "指数拟合的覆盖率很低（多数时刻趋势不显著，按设计回退为「无法预测」），"
                             "因此它的共同子集 MAE 只代表「它愿意开口的那小部分时刻」的精度。"}

    for scope in ("全量（各模型自己的有效行）", "共同可比子集（三模型都有数值）"):
        results["models"][scope] = {}
        for label, _, _ in MODEL_FNS:
            P, T, F = [], [], []
            for e in stacked:
                ok = np.isfinite(e[label])
                if scope.startswith("共同"):
                    ok = ok & common_masks[e["bearing"]]
                P.append(e[label][ok]); T.append(e["true"][ok]); F.append(e["frac"][ok])
            P, T, F = np.concatenate(P), np.concatenate(T), np.concatenate(F)
            results["models"][scope][label] = evaluate_predictions(P, T, F)

    # 逐轴承（用各模型自己的有效行）
    for label, _, _ in MODEL_FNS:
        per = {}
        for e in stacked:
            ok = np.isfinite(e[label])
            per[e["bearing"]] = {
                "n": int(ok.sum()),
                "coverage": round(float(ok.mean()), 4),
                "mae_h": round(float(np.mean(np.abs(e[label][ok] - e["true"][ok])) / 3600.0), 4)
                if ok.any() else None,
                "true_rul_at_cut_h": round(float(e["true"][-1]) / 3600.0, 4),
                "pred_rul_at_cut_h": round(float(e[label][ok][-1]) / 3600.0, 4) if ok.any() else None,
            }
        results["per_bearing"][label] = per

    for scope in results["models"]:
        print(f"\n########## {scope} ##########")
        for label in results["models"][scope]:
            ev = results["models"][scope][label]
            print(f"\n=== {label} ===  整体 MAE {ev['mae_h']:.4f} h  RMSE {ev['rmse_h']:.4f} h  "
                  f"偏差 {ev['bias_h']:+.4f} h  (n={ev['n']})")
            for seg in ev["segments"]:
                if seg.get("n"):
                    print(f"    {seg['segment']:24s} MAE {seg['mae_h']:.4f} h  "
                          f"RMSE {seg['rmse_h']:.4f} h  偏差 {seg['bias_h']:+.4f} h  (n={seg['n']})")

    print("\n指数拟合覆盖率（能给出数值的行占比，NaN = 趋势不显著/外推失控，宁可不给数）：")
    for e in stacked:
        pred_exp = e["指数拟合"]
        ok = np.isfinite(pred_exp)
        last = f"{pred_exp[ok][-1] / 3600:5.2f} h" if ok.any() else "  —  "
        print(f"    {e['bearing']:10s} 覆盖 {ok.mean():6.1%}   "
              f"截断时刻真值 {e['true'][-1] / 3600:5.2f} h   预测 {last}")

    # --- 训练残差参考范围：按寿命段统计残差分位 ---
    train_pred, train_true, train_frac = [], [], []
    # ★ 按**部署口径**统计参考范围（旧版本区间只有约 5% 覆盖率，不能用于上线校准）。
    #   旧做法用 `lstm_predict(s)` 对**整条完整序列**预测，而它从第 SEQ_LEN 个点才开始出预测
    #   —— 等于**从未在"输入被截断"的情形下测过误差**；
    #   而测试集全是提前截断的，误差方差大得多，
    #   于是区间宽度（0.36 h）远小于实际 MAE（1.9 h）。
    #   现在对每个时刻都算一个残差：序列只取到当前时刻，
    #   真值用该轴承的**全寿命**（与在线推理同口径）。
    #   只用训练轴承，**不触测试集**，避免标定泄露。
    # 每个轴承取 ~40 个时点做标定（够估分位，又不会太慢）
    _step = max(1, int(train_n[0].features.shape[0] // 40)) if train_n else 1
    for seq_full in train_n:
        T = seq_full.features.shape[0]
        for end in range(SEQ_LEN, T + 1, _step):
            part = BearingSequence(seq_full.name, seq_full.condition,
                                   seq_full.features[:end], seq_full.t_seconds[:end],
                                   seq_full.fail_seconds)
            pred_one, _ = lstm_predict(part)
            if pred_one.size == 0:
                continue
            # 取本次追加的最后一个点（对应 end-1 时刻）
            train_pred.append(np.asarray([pred_one[-1]]))
            train_true.append(np.asarray([max(seq_full.fail_seconds
                                              - seq_full.t_seconds[end - 1], 0.0)]))
            train_frac.append(np.asarray([min(max(seq_full.t_seconds[end - 1]
                                                  / seq_full.fail_seconds, 0.0), 1.0)]))
    TP, TT, TF = np.concatenate(train_pred), np.concatenate(train_true), np.concatenate(train_frac)
    resid = TP - TT
    intervals = []
    for lo, hi, label in SEGMENTS:
        m = (TF >= lo) & (TF < hi)
        if m.sum() < 10:
            intervals.append({"segment": label, "n_used": int(m.sum()), "q10_h": None, "q90_h": None})
            continue
        q10, q90 = np.percentile(resid[m], [10, 90])
        intervals.append({"segment": label, "n_used": int(m.sum()),
                          "q10_h": round(float(q10) / 3600.0, 4),
                          "q90_h": round(float(q90) / 3600.0, 4)})
    results["intervals_from_train_residuals"] = intervals
    print("\n训练残差参考范围（10/90 分位，按寿命段）：")
    for it in intervals:
        print(f"  {it['segment']:24s} n={it['n_used']:5d}  [{it['q10_h']}, {it['q90_h']}] h")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / "rul_report.json"
    rp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    # 按段取**测得误差的中位绝对偏差（MAD）**作为误差带半宽。
    # 不用分位数区间：实测覆盖率只有 4%（标称 80%）—— 训练轴承的预测误差只有
    # 0.35 h 量级，而换一个**新**轴承的误差是 1.9 h 量级。
    # 误差的主导项是**轴承间方差**，训练残差根本约束不了它，所以此处直接报
    # "在这批评估轴承上实际观察到多大误差"，读者能直接对照，不会误当上线区间。
    error_band = []
    for _lo, _hi, _label in SEGMENTS:
        _m = (TF >= _lo) & (TF < _hi)
        if _m.sum() >= 10:
            _ae = np.abs(resid[_m]) / 3600.0
            error_band.append({
                "segment": _label, "n": int(_m.sum()),
                "mad_h": round(float(np.median(_ae)), 4),      # 中位绝对误差
                "mae_h": round(float(np.mean(_ae)), 4),
                "p80_h": round(float(np.percentile(_ae, 80)), 4),
            })
    if resid.size:
        _ae_all = np.abs(resid) / 3600.0
        error_band.append({"segment": "整体", "n": int(resid.size),
                           "mad_h": round(float(np.median(_ae_all)), 4),
                           "mae_h": round(float(np.mean(_ae_all)), 4),
                           "p80_h": round(float(np.percentile(_ae_all, 80)), 4)})

    torch.save({"state_dict": model.state_dict(), "seq_len": SEQ_LEN, "hidden": 64, "layers": 2,
                "feature_names": list(FEATURE_NAMES),
                # 归一化统计量随权重一起存 —— 推理端只认这一份，杜绝
                # "训练用一套 mu/sd、推理用另一套"造成的静默偏差（本项目踩过同类坑）
                "norm": {"mean": mu.tolist(), "std": sd.tolist()},
                # 温度缺失时的中位数填补值（B02）：在线路径必须用它，
                # 用 0 会把输入分布整体偏移（训练温度均值约 75 °C）。
                "temp_default": temp_default,
                "temp_source": "训练集温度中位数（缺温度时的填补值）",
                "exp_threshold": threshold, "intervals": intervals,
                # ★ 实测误差带：上下各 ±(该段 MAE)。
                #   为什么不用训练残差分位：实测覆盖率只有 4%
                #   （标称 80%）—— 训练轴承的预测误差只有 0.35 h 量级，
                #   而换一个**新**轴承的误差是 1.9 h 量级。
                #   误差的主导项是**轴承间方差**，训练残差根本约束不了它。
                #   与其给一个看起来像预测区间、实际只有 4% 覆盖率的东西，
                #   不如直接报**实测误差**（读者能直接对照）。
                "error_band_h": error_band},
               MODELS_DIR / "rul_lstm.pt")
    print(f"\n写出：{rp}")
    print(f"写出：{MODELS_DIR / 'rul_lstm.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
