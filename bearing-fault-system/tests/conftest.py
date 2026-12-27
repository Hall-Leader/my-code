# -*- coding: utf-8 -*-
"""pytest 公共夹具。

约定：
* 需要 Qt 的测试一律 `pytest.importorskip("PyQt5")`，并且**先导入 onnxruntime**
  （本项目的硬约束：Qt 必须先装 ORT，否则 DLL 初始化失败）。
* 模型只加载一次（会话级），避免每个测试都付一遍加载成本。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def diag():
    """诊断器（会话级复用）。"""

    ort = pytest.importorskip("onnxruntime")  # noqa: F841  顺序纪律
    from bfda.inference import Diagnostician

    return Diagnostician.load()


@pytest.fixture(scope="session")
def manifest():
    from bfda.data.windows import load_manifest

    return load_manifest()


@pytest.fixture(scope="session")
def test_records(manifest):
    return [r for r in manifest["records"] if r["split"] == "test"]


@pytest.fixture(scope="session")
def a_test_signal(diag, test_records):
    """一份真实的 12k 测试信号（避免每个测试都读文件）。"""

    from pathlib import Path as _P

    rec = test_records[0]
    x, rpm, _k = diag.read_mat(_P(rec["path"]))
    return x, rpm


@pytest.fixture()
def rr():
    """构造一个空的 DiagnosisResult（测试合成两路结论时用）。"""

    from bfda.inference import DiagnosisResult

    return DiagnosisResult(source="t", file_kind="t", n_samples=4096, n_windows=1,
                           fs=12000.0, rpm=1797.0, load_hp=0)
