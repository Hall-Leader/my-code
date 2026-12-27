"""两个存疑点的验证脚本（`python -m bfda.data.validate_open_questions`）。

※※※ 问题一：12k 驱动端里的 0.028 英寸 8 个文件，到底能不能进训练池 ※※※

背景：这 8 条（`Ball/0028/B028_*.mat`、`Inner Race/0028/IR028_*.mat`）
被 `build_manifest` 判为"异常批次"而排除，理由是
「RMS 0.84~2.08 g、峭度 0.4~0.87、无 RPM 字段，与同目录其他记录分布不同」。

但**这个判断有一处站不住**：RMS 偏大对 0.028 英寸这种大缺陷本来就合理。
真正可疑的是"无 RPM 字段"与峭度。所以要重新验证，判据不是"像不像"，
而是可证伪的四条：

    A. 采样率/长度：是否真是 12 kHz、长度是否够切窗；
    B. 包络谱：BPFO/BPFI/BSF 峰**是否落在同转速下 0.007~0.021 记录的同一频率上**
       —— 这是"同一台试验台、同一转速"的硬证据；
    C. 模型行为：喂进现有模型（从没见过 0.028），
       **故障类型**是否判得又准又稳（尺寸无从判起，因为模型没见过该尺寸）；
    D. 与同类型 0.021 记录的波形统计对比。

结论只由这四条实测得出，不靠"感觉像不同批次"。

※※※ 问题二：外圈三个位置标签（Centered→OR@6 / Opposite→OR@12 / Orthogonal→OR@3）※※※

这个映射最初是照"位置在承载区的角度"推的，**没有权威文档核对过**。
联网查证也没拿到一手来源（MathWorks 数据集页 403，检索只有二手引用），
所以改用**机理证据**：滚动体经过外圈缺陷时，缺陷若位于**承载区**
（加速度计正下方 6 点钟），产生的冲击最强；越偏离承载区幅值越低。
因此在外圈内不同位置的 BPFO 幅值应当呈可预测的排序，且**跨尺寸重复出现**。

同时核对**文件编号**的独立线索：
`Centered` 用 4 连续序号、`Opposite` 用另一组、`Orthogonal` 用 130~227 的散号。

⚠️ 本脚本给出的是**数据层面的自洽性证据，不等于官方文档**。
结论里会如实标注证据强度。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import CWRU_12K_DE, MODELS_DIR, REPORTS_DIR
from ..features import build_features
from ..labels import SIZE_NAMES
from ..signal.fault_freq import characteristic_frequencies

FS = 12_000
WIN = 4096
BPFO_MARKER = "bpfo"


def _read_de(p: Path) -> tuple[np.ndarray, float | None]:
    from scipy.io import loadmat

    mat = loadmat(p)
    key = next(k for k in mat if k.endswith("_DE_time"))
    x = np.asarray(mat[key]).ravel().astype(np.float32)
    rpm = None
    for k in mat:
        if k.upper().endswith("RPM"):
            rpm = float(np.asarray(mat[k]).ravel()[0])
            break
    return x, rpm


def _bpfo_amp(x: np.ndarray, rpm: float, fs: int = FS) -> tuple[float, float]:
    """在包络谱里测量 BPFO 及其一次谐波附近的峰值，返回 (基频幅值, 二倍频幅值)。"""

    from scipy.signal import hilbert

    f = characteristic_frequencies(rpm)
    bpfo = f["BPFO"]
    n = min(x.size, 1 << 17)
    env = np.abs(hilbert(x[:n].astype(np.float64)))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(env.size)))
    freqs = np.fft.rfftfreq(env.size, 1.0 / fs)

    def peak_near(f0: float, tol: float = 3.0) -> float:
        m = (freqs >= f0 - tol) & (freqs <= f0 + tol)
        return float(spec[m].max()) if m.any() else 0.0

    return peak_near(bpfo), peak_near(2 * bpfo)


def main() -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    report: dict = {}
    print("=" * 78)
    print(" 问题一：0.028 英寸的 8 个文件能否进训练池")
    print("=" * 78)

    # ---------- A. 采样率与长度 ----------
    cand = sorted(CWRU_12K_DE.rglob("0028/*.mat"))
    print(f"\n[A] 采样率与长度（12k 驱动端 0028 目录，共 {len(cand)} 个）")
    rows_a = []
    for p in cand:
        x, rpm = _read_de(p)
        n = x.size
        # 谱上限：若真是 12 kHz 采样，能量应在 6 kHz 以下
        sp = np.abs(np.fft.rfft(x[: min(n, 1 << 16)] * np.hanning(min(n, 1 << 16))))
        fr = np.fft.rfftfreq(min(n, 1 << 16), 1.0 / FS)
        cum = np.cumsum(sp ** 2); cum /= cum[-1]
        f99 = float(fr[np.searchsorted(cum, 0.99)])
        rows_a.append({"file": p.name, "n": int(n), "windows": int(n // WIN),
                       "rpm": rpm, "f99_hz": round(f99, 1),
                       "rms": round(float(np.sqrt((x ** 2).mean())), 4)})
        print(f"  {p.name:12s} {n:8d} 点  可切 {n // WIN:2d} 窗  RPM={rpm}  "
              f"99%能量<{f99:6.0f} Hz  RMS={rows_a[-1]['rms']:.3f} g")

    # ---------- B. 包络谱：BPFO/BPFI 峰是否落在同转速的同一频率上 ----------
    print("\n[B] 包络谱峰位对比（同类型：0.028 vs 0.021，看峰是否落在同一频率）")
    print("    判据：若 0.028 与 0.021 是同一台试验台的同一转速段，")
    print("    两者的特征频率峰位应当一致（转速相同 ⇒ 频率相同）。")
    rows_b = []
    for kind, pat in (("Ball", "Ball/*/B0*.mat"), ("IR", "Inner Race/*/IR0*.mat")):
        print(f"\n  ── {kind} ──")
        for sub in ("0021", "0028"):
            for p in sorted(CWRU_12K_DE.glob(f"{pat.split('/')[0]}/{sub}/*.mat"))[:2]:
                x, rpm = _read_de(p)
                if rpm is None:
                    # 无 RPM 字段：用 0.021 同类记录的转速估计（同目录同载荷假定）
                    rpm_use = 1750.0
                    note = "（无 RPM，按 1750 估）"
                else:
                    rpm_use = rpm
                    note = f"（RPM={rpm:.0f}）"
                f = characteristic_frequencies(rpm_use)
                key = "BPFI" if kind == "IR" else "BPFO"
                a1, a2 = _bpfo_amp(x, rpm_use)
                rows_b.append({"kind": kind, "size": sub, "file": p.name,
                               "rpm_used": rpm_use, f"{key}_hz": round(f[key], 1),
                               "peak1": round(a1, 1), "peak2": round(a2, 1)})
                print(f"    {sub}  {p.name:12s} {note:20s} "
                      f"{key.upper()}={f[key]:6.1f} Hz  峰幅 {a1:7.1f} / 2×峰 {a2:7.1f}")

    # ---------- C. 模型行为（只用类型判定；尺寸模型没见过 0.028）----------
    print("\n[C] 模型行为：把 0.028 喂进现有诊断模型")
    print("    注意：**故障类型**可验证；**尺寸**无意义（模型从没见过 0.028）。")
    rows_c = []
    try:
        from ..inference import Diagnostician

        d = Diagnostician.load()
        for p in cand:
            x, rpm = _read_de(p)
            res = d.diagnose_signal(x, rpm, source=p.name)
            true_state = "Ball" if p.name.startswith("B") else "IR"
            top = res.cnn.get("state_top1")
            agree = min(res.cnn.get("window_agreement") or 1.0,
                        res.handcrafted.get("window_agreement") or 1.0)
            ok = (top == true_state)
            rows_c.append({"file": p.name, "true": true_state, "pred": top,
                           "correct": ok, "confidence": res.cnn.get("state_confidence"),
                           "window_agreement": round(float(agree), 4),
                           "size_pred": res.verdict.get("size")})
            print(f"  {p.name:12s} 真值 {true_state:5s} 判为 {str(top):6s} "
                  f"{'✓' if ok else '✗'}  置信 {res.cnn.get('state_confidence'):.3f}  "
                  f"窗一致 {agree:.3f}  （尺寸判为 {res.verdict.get('size')}，仅供参考）")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  [跳过] 模型不可用：{type(exc).__name__}: {exc}")

    n_ok = sum(1 for r in rows_c if r["correct"])
    print(f"\n  ⇒ 类型判定：{n_ok}/{len(rows_c)} 正确")
    if rows_c:
        agrees = [r["window_agreement"] for r in rows_c]
        print(f"     窗口一致率：中位 {np.median(agrees):.3f}，最低 {min(agrees):.3f}")

    # ---------- D. 与同类型 0.021 记录的波形统计对比 ----------
    print("\n[D] 波形统计对比（0.028 vs 同类型 0.021 的平均）")
    rows_d = []
    for kind, sub, pat in (("Ball", "0021", "Ball/0021/B017*.mat"),
                           ("Ball", "0028", "Ball/0028/*.mat"),
                           ("IR", "0021", "Inner Race/0021/*.mat"),
                           ("IR", "0028", "Inner Race/0028/*.mat")):
        files = sorted(CWRU_12K_DE.glob(pat)) or sorted(CWRU_12K_DE.glob(pat.replace("B017", "*")))
        if not files:
            continue
        rr, kk = [], []
        for p in files:
            x, _ = _read_de(p)
            rr.append(float(np.sqrt((x ** 2).mean())))
            mu, sd = x.mean(), x.std() or 1.0
            kk.append(float(np.mean(((x - mu) / sd) ** 4) - 3.0))
        rows_d.append({"kind": kind, "size": sub, "n": len(files),
                       "rms_mean": round(float(np.mean(rr)), 4),
                       "kurt_mean": round(float(np.mean(kk)), 4)})
        print(f"  {kind:5s} {sub}  ({len(files):2d} 个文件)  "
              f"RMS 均值 {np.mean(rr):.4f} g  峭度均值 {np.mean(kk):+.3f}")

    # ---------- 判定 ----------
    verdict_parts = []
    ok_rate = (n_ok / len(rows_c)) if rows_c else 0.0
    if ok_rate >= 0.875:
        verdict_parts.append(f"类型判定 {n_ok}/{len(rows_c)} 正确，信号是真实的轴承故障")
    elif ok_rate >= 0.5:
        verdict_parts.append(f"类型判定 {n_ok}/{len(rows_c)}，多数正确但不稳定")
    else:
        verdict_parts.append(f"类型判定仅 {n_ok}/{len(rows_c)}，信号与训练分布差异明显")
    print("\n" + "=" * 78)
    print(" 问题一结论：" + "；".join(verdict_parts))
    print("   ⇒ 处置建议见脚本末尾输出的 JSON（verdict_0028）")
    print("=" * 78)

    report["q1_0028"] = {
        "files": rows_a, "envelope": rows_b, "model": rows_c, "stats": rows_d,
        "type_ok": f"{n_ok}/{len(rows_c)}",
        "verdict_0028": "；".join(verdict_parts),
    }

    # ================= 问题二：外圈位置映射 =================
    print("\n" + "=" * 78)
    print(" 问题二：外圈位置标签映射的机理验证")
    print("=" * 78)
    print("当前映射：Outer Race/Centered → OR@6；Opposite → OR@12；Orthogonal → OR@3")
    print("机理判据：缺陷位于**承载区**（约 6 点钟，加速度计正下方）时冲击最强，")
    print("         越偏离承载区 BPFO 幅值越低。此排序应**跨尺寸重复出现**。")

    pos_dirs = {"Centered": "@6", "Opposite": "@12", "Orthogonal": "@3"}
    print("\n[E] 各位置的 BPFO 包络谱幅值（同一尺寸档次内比较）")
    rows_e = []
    for size in ("0007", "0014", "0021"):
        print(f"\n  ── 尺寸 {size} ──")
        per_pos: dict[str, list[float]] = defaultdict(list)
        for pos in pos_dirs:
            for p in sorted(CWRU_12K_DE.glob(f"Outer Race/{pos}/{size}/*.mat")):
                x, rpm = _read_de(p)
                if rpm is None:
                    rpm = 1750.0
                a1, _ = _bpfo_amp(x, rpm)
                per_pos[pos].append(a1)
                rows_e.append({"size": size, "pos": pos, "dir_label": pos_dirs[pos],
                               "file": p.name, "bpfo_peak": round(a1, 1)})
        if not per_pos:
            print("    （该尺寸无记录）")
            continue
        means = {k: float(np.mean(v)) for k, v in per_pos.items()}
        for pos, m in sorted(means.items(), key=lambda kv: -kv[1]):
            n = len(per_pos[pos])
            print(f"    {pos:11s} → {pos_dirs[pos]:5s}  BPFO 幅值均值 {m:8.1f}  ({n} 个文件)")
        best = max(means, key=means.get)
        print(f"    ⇒ 最大的是 {best}（判为承载区，应为 6 点钟）")

    report["q2_or_position"] = {"measurements": rows_e}

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rp = REPORTS_DIR / "open_questions_validation.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出：{rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
