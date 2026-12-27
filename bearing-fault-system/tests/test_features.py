# -*- coding: utf-8 -*-
"""18 维手工特征：训练与推理必须**用同一份实现**（历史上分叉过一次）。"""

import numpy as np
import pytest


def test_feature_count_and_names():
    from bfda.features import FEATURE_NAMES, build_features

    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 1, 4096)).astype(np.float32)
    f = build_features(x)
    assert f.shape == (4, len(FEATURE_NAMES))


def test_feature_impl_matches_training_side():
    """推理侧与训练侧的特征实现必须逐位一致。"""

    from bfda.features import build_features as infer_build
    from bfda_models.train_baselines import build_features as train_build

    rng = np.random.default_rng(1)
    for shape in ((8, 1, 4096), (3, 1, 4096)):
        x = rng.standard_normal(shape).astype(np.float32)
        a = infer_build(x)
        b = train_build(x)
        assert np.array_equal(np.nan_to_num(a), np.nan_to_num(b))


def test_features_finite_on_degenerate_input():
    from bfda.features import build_features

    for x in (np.zeros((2, 1, 4096), np.float32),
              np.full((2, 1, 4096), 1e-12, np.float32)):
        f = build_features(x)
        assert np.all(np.isfinite(f)), "退化输入不该产生 NaN/Inf 特征"
