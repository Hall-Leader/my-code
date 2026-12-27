from __future__ import annotations

import importlib.util
import csv
from pathlib import Path

import pytest
import numpy as np
from scipy.io import savemat


def _module():
    path = Path(__file__).parents[1] / "scripts" / "probe_full_cwru.py"
    spec = importlib.util.spec_from_file_location("probe_full_cwru", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_resolve_root_prefers_explicit_argument(tmp_path, monkeypatch):
    module = _module()
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    env = tmp_path / "env"
    env.mkdir()
    monkeypatch.setenv("BFDA_CWRU_ROOT", str(env))

    assert module.resolve_root(explicit) == explicit


def test_resolve_root_uses_environment_and_reports_missing(tmp_path, monkeypatch):
    module = _module()
    configured = tmp_path / "configured"
    configured.mkdir()
    monkeypatch.setenv("BFDA_CWRU_ROOT", str(configured))
    assert module.resolve_root(None) == configured

    monkeypatch.setenv("BFDA_CWRU_ROOT", str(tmp_path / "missing"))
    try:
        module.resolve_root(None)
    except FileNotFoundError as exc:
        assert "BFDA_CWRU_ROOT" in str(exc)
    else:
        raise AssertionError("missing CWRU root should raise FileNotFoundError")


def test_probe_runs_inventory_from_explicit_root(tmp_path, monkeypatch):
    module = _module()
    root = tmp_path / "cwru"
    base = root / "12k Drive End Bearing Fault Data" / "Ball" / "0007"
    base.mkdir(parents=True)
    savemat(base / "B007_0.mat", {"X118_DE_time": np.ones(4096)})
    report_dir = tmp_path / "reports"
    monkeypatch.setattr(module, "REPORTS", report_dir)
    assert module.main(root) == 0
    with (report_dir / "full_cwru_inventory.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["windows_de"] == "1"


def test_empty_or_invalid_explicit_root_does_not_silently_select_other_data(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setenv("BFDA_CWRU_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="cwru-root"):
        module.resolve_root(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="MATLAB"):
        module.main(tmp_path)
