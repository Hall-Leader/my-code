# -*- coding: utf-8 -*-
"""可移植性（审查 #4）：源码里不该写死某台机器的路径。"""

import os
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("rel", ["bfda/config.py", "bfda/data/record_list.py"])
def test_no_hardcoded_user_paths(rel):
    text = (SRC / rel).read_text(encoding="utf-8")
    for marker in ("C:\\Users\\", "C:/Users/", "/home/", "/Users/"):
        assert marker not in text, f"{rel} 里仍有硬编码本机路径：{marker}"


def test_cwru_root_configurable(monkeypatch, tmp_path):
    """环境变量应能覆盖数据集根目录。"""

    import importlib

    fake = tmp_path / "CRWU"
    fake.mkdir()
    monkeypatch.setenv("BFDA_CWRU_ROOT", str(fake))
    import bfda.config as cfg

    reloaded = importlib.reload(cfg)
    try:
        assert Path(reloaded.CWRU_ROOT) == fake
    finally:
        monkeypatch.delenv("BFDA_CWRU_ROOT", raising=False)
        importlib.reload(cfg)


def test_selfcheck_report_prefers_writable_dir():
    from bfda.selfcheck import _report_candidates

    cands = _report_candidates(Path("X:/nonexistent"))
    assert len(cands) >= 3
    # 首选不该是 exe 同级（只读安装时不可写）
    assert str(cands[0]) != "X:/nonexistent"


def test_diagnosis_guide_is_resolvable():
    """原理图解必须能从源码树/发行包的候选路径中实际找到。"""

    from bfda.gui.main_window import diagnosis_guide_candidates, diagnosis_guide_path

    guide = diagnosis_guide_path()
    assert guide is not None, [str(p) for p in diagnosis_guide_candidates()]
    assert guide.name == "diagnosis-guide.html"
    assert guide.stat().st_size > 50_000


@pytest.mark.skipif(os.name != "nt", reason="Windows Shell 打开路径仅适用于 Windows")
def test_local_document_uses_windows_shell(monkeypatch, tmp_path):
    """没有可用浏览器时，仍要退到 Windows Shell 并确认窗口出现。"""

    from bfda.gui import main_window

    target = tmp_path / "guide.html"
    target.write_text("<!doctype html><title>guide</title>", encoding="utf-8")
    opened: list[str] = []
    monkeypatch.setattr(main_window, "browser_executables", lambda: [])
    monkeypatch.setattr(main_window, "_document_window_open", lambda *a, **k: True)
    monkeypatch.setattr(main_window.os, "startfile", opened.append, raising=False)

    handler = main_window.open_local_document(target)

    assert handler == "Windows Shell"
    assert opened == [str(target.resolve())]


@pytest.mark.skipif(os.name != "nt", reason="浏览器启动探测仅在 Windows 上执行")
def test_local_document_prefers_browser_executable(monkeypatch, tmp_path):
    """旧实现依赖文件关联；现在优先直接启动浏览器可执行文件。"""

    from bfda.gui import main_window

    target = tmp_path / "guide.html"
    target.write_text("<!doctype html><title>guide</title>", encoding="utf-8")
    argv: list[list[str]] = []
    monkeypatch.setattr(main_window, "browser_executables",
                        lambda: [("Microsoft Edge", Path("C:/fake/msedge.exe"))])
    monkeypatch.setattr(main_window.subprocess, "Popen",
                        lambda args, **kw: argv.append(list(args)))
    monkeypatch.setattr(main_window, "_document_window_open", lambda *a, **k: True)

    handler = main_window.open_local_document(target)

    assert handler.startswith("Microsoft Edge")
    assert argv and argv[0][-1] == target.resolve().as_uri()


def test_document_window_probe_reads_guide_title():
    """窗口标题探针要用页面 <title> 的前几个字，避免等错窗口。"""

    from bfda.gui.main_window import _guide_title_hint, diagnosis_guide_path

    guide = diagnosis_guide_path()
    assert guide is not None
    hint = _guide_title_hint(guide)
    assert hint and "振动" in hint

