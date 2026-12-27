"""Calibrate RUL prediction bands on bearings separate from model training.

A bearing contributes one maximum absolute error, so correlated windows are
never counted as independent calibration examples. Validation uses different
bearings. Segment selection uses predicted life fraction; true life fraction
is reserved for reporting coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from bfda.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR

SEGMENTS = ((0.0, 0.70, "0~70%"), (0.70, 0.90, "70~90%"), (0.90, 1.01, "90~100%"))
DEFAULT_CALIBRATION_BEARINGS = (
    "Bearing1_3", "Bearing1_4", "Bearing1_6", "Bearing2_3", "Bearing2_4", "Bearing2_6",
)


def _arrays(predictions, truths, life_fractions, groups):
    pred, true, frac = [np.asarray(x, dtype=np.float64).ravel()
                        for x in (predictions, truths, life_fractions)]
    group = np.asarray(groups, dtype=str).ravel()
    if not (pred.size == true.size == frac.size == group.size):
        raise ValueError("predictions, truths, life_fractions and groups must have equal length")
    if not (np.isfinite(pred).all() and np.isfinite(true).all() and np.isfinite(frac).all()):
        raise ValueError("calibration inputs must be finite")
    if ((frac < 0) | (frac > 1)).any():
        raise ValueError("life fractions must be in [0, 1]")
    return pred, true, frac, group


def _radius(errors, groups, coverage):
    scores = np.asarray([errors[groups == group].max() for group in np.unique(groups)])
    rank = math.ceil((scores.size + 1) * coverage - 1e-12)
    if not scores.size or rank > scores.size:
        return None
    # Round outwards, preserving coverage after metadata serialization.
    return math.ceil(float(np.sort(scores)[rank - 1]) * 10000) / 10000


def calibrate_intervals(predictions, truths, life_fractions, groups,
                        target_coverage=0.80, source="held_out_bearings") -> dict:
    if not 0.0 < target_coverage < 1.0:
        raise ValueError("coverage must be in (0, 1)")
    pred, true, frac, group = _arrays(predictions, truths, life_fractions, groups)
    errors = np.abs(true - pred)
    unique_groups = np.unique(group)
    radius = _radius(errors, group, target_coverage)
    result = {
        "status": "calibrated" if radius is not None else "unavailable",
        "method": "bearing_max_absolute_error",
        "source": source, "target_coverage": target_coverage,
        "selection": "predicted_life_fraction", "n_used": int(pred.size),
        "n_groups": int(unique_groups.size), "groups": unique_groups.tolist(),
        "segments": [],
    }
    if radius is None:
        result["reason"] = "too few independent bearings for the requested coverage"
        return result
    for low, high, label in SEGMENTS:
        mask = (frac >= low) & (frac < high)
        local_radius = _radius(errors[mask], group[mask], target_coverage)
        pooled = local_radius is None
        width = radius if pooled else local_radius
        result["segments"].append({
            "segment": label, "n_used": int(mask.sum()),
            "n_groups": int(np.unique(group[mask]).size),
            "source": "pooled_bearings" if pooled else "segment_bearings",
            "offset_low_h": -width, "offset_high_h": width,
        })
    return result


def evaluate_intervals(segments, predictions, truths, life_fractions, groups,
                       selection_fractions) -> dict:
    pred, true, frac, group = _arrays(predictions, truths, life_fractions, groups)
    selected = np.asarray(selection_fractions, dtype=np.float64).ravel()
    if selected.size != pred.size or not np.isfinite(selected).all():
        raise ValueError("selection_fractions must be finite and match predictions")
    indices = np.where(selected < 0.70, 0, np.where(selected < 0.90, 1, 2))
    offsets = np.asarray([[s["offset_low_h"], s["offset_high_h"]] for s in segments])
    lower = np.maximum(pred + offsets[indices, 0], 0.0)
    upper = np.maximum(pred + offsets[indices, 1], 0.0)
    hits = (true >= lower) & (true <= upper)

    def summary(mask):
        return {"n": int(mask.sum()),
                "coverage": float(hits[mask].mean()) if mask.any() else None,
                "mean_width_h": float((upper - lower)[mask].mean()) if mask.any() else None}

    return {
        **summary(np.ones(pred.size, dtype=bool)),
        "n_groups": int(np.unique(group).size), "groups": np.unique(group).tolist(),
        "segments": [{"segment": label, **summary((frac >= low) & (frac < high))}
                     for low, high, label in SEGMENTS],
        "per_bearing": {name: summary(group == name) for name in np.unique(group)},
    }


def validate_intervals(calibrated, predictions, truths, life_fractions, groups,
                       selection_fractions) -> dict:
    overlap = set(calibrated["groups"]) & set(np.asarray(groups).tolist())
    if overlap:
        raise ValueError(f"calibration/validation groups overlap: {sorted(overlap)}")
    if calibrated["status"] == "unavailable":
        return calibrated
    validation = evaluate_intervals(calibrated["segments"], predictions, truths,
                                    life_fractions, groups, selection_fractions)
    # Every reported life segment must be observed and meet the target.
    sufficient = validation["n_groups"] >= 2 and all(
        row["coverage"] is not None and row["coverage"] >= calibrated["target_coverage"]
        for row in validation["segments"])
    return {**calibrated, "status": "validated" if sufficient else "validation_failed",
            "validation": validation}


def model_signature(models_dir: Path, meta: dict) -> str:
    digest = hashlib.sha256()
    for path in sorted(models_dir.glob("rul_lstm.onnx*")):
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    fields = {key: meta.get(key) for key in ("norm", "seq_len", "temp_default", "feature_names")}
    digest.update(json.dumps(fields, sort_keys=True).encode())
    return digest.hexdigest()


def collect_predictions(models_dir=MODELS_DIR, processed_dir=PROCESSED_DIR):
    """Batch ONNX inference, applying the same causal cumulative minimum as runtime."""
    from bfda.ort_backend import load_rul_model
    from bfda.rul_predictor import LIFESPAN_FALLBACK, LIFESPAN_PRIOR_H

    model = load_rul_model(models_dir)
    meta = json.loads((processed_dir / "pronostia_features_meta.json").read_text(encoding="utf-8"))
    train = {name for name, info in meta["bearings"].items() if info["source"] == "learning"}
    mu, sd = model.norm
    length = int(model.meta["seq_len"])
    collected = {key: [] for key in ("predictions", "truths", "life_fractions", "selection_fractions", "groups")}
    with np.load(processed_dir / "pronostia_features.npz", allow_pickle=False) as npz:
        for name, info in sorted(meta["bearings"].items()):
            if info["source"] != "test" or name in train:
                continue
            features = np.array(npz[f"{name}__features"], dtype=np.float32, copy=True)
            if features.shape[0] < length:
                continue
            features[~np.isfinite(features[:, -1]), -1] = model.meta["temp_default"]
            normalized = (features - mu) / sd
            windows = np.lib.stride_tricks.sliding_window_view(normalized, length, axis=0).transpose(0, 2, 1)
            raw = np.concatenate([model.rul(windows[i:i + 256]).ravel()
                                  for i in range(0, len(windows), 256)])
            raw = np.clip(raw, 0.0, 1.0)
            scale = LIFESPAN_PRIOR_H.get(int(info["condition"]), LIFESPAN_FALLBACK)[1]
            predictions = np.round(np.minimum.accumulate(raw.astype(np.float64) * scale), 4)
            times = np.asarray(npz[f"{name}__t"], dtype=np.float64)[length - 1:]
            fail = float(info["fail_seconds"])
            values = (predictions, np.maximum(fail - times, 0.0) / 3600.0,
                      np.clip(times / fail, 0, 1), 1.0 - raw,
                      np.repeat(name, raw.size))
            for key, value in zip(collected, values):
                collected[key].append(value)
    return {key: np.concatenate(value) for key, value in collected.items()}, model.meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=float, default=0.80)
    parser.add_argument("--write-model-meta", action="store_true")
    args = parser.parse_args(argv)
    arrays, model_meta = collect_predictions()
    calibration_mask = np.isin(arrays["groups"], DEFAULT_CALIBRATION_BEARINGS)
    result = calibrate_intervals(
        arrays["predictions"][calibration_mask], arrays["truths"][calibration_mask],
        arrays["selection_fractions"][calibration_mask], arrays["groups"][calibration_mask],
        args.coverage, source="PRONOSTIA Test_set fixed bearing split")
    other = ~calibration_mask
    result = validate_intervals(result, arrays["predictions"][other], arrays["truths"][other],
                                arrays["life_fractions"][other], arrays["groups"][other],
                                arrays["selection_fractions"][other])
    result["model_signature"] = model_signature(MODELS_DIR, model_meta)
    result["limitation"] = "基于现有评估数据的分组验证；不代表全新现场数据的覆盖率保证。"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "rul_interval_calibration.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_model_meta:
        model_meta["interval_calibration"] = result
        if "intervals" in model_meta:
            model_meta["intervals_reference"] = model_meta.pop("intervals")
        (MODELS_DIR / "rul_onnx_meta.json").write_text(
            json.dumps(model_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
