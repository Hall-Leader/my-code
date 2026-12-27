# -*- coding: utf-8 -*-
"""
前端静态回归检查（对应代码审阅 第 3、4、10、17、18 项）。

说明：这里不做浏览器渲染测试，而是对 static/app.js 的关键实现做静态断言，
防止修复过的安全问题在校验/重构时被改回去。真正的浏览器测试可以后续用
Playwright / jsdom 补充。
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
INDEX_HTML = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")


def test_no_html_injection_in_model_summary():
    # 模型名称来自导入 JSON / AI 识图，禁止再用 innerHTML 拼接
    assert 'modelSummary").innerHTML' not in APP_JS
    assert "document.createTextNode" in APP_JS
    assert 'document.createElement("br")' in APP_JS


def test_innerhtml_only_uses_constant_markup():
    for number, line in enumerate(APP_JS.splitlines(), 1):
        if "innerHTML" in line and "对应代码审阅" not in line:
            assert "${" not in line, f"第 {number} 行 innerHTML 含有插值：{line.strip()}"


def test_sync_uses_version_and_abort_controller():
    assert "base_version" in APP_JS
    assert "AbortController" in APP_JS
    assert "syncSeq" in APP_JS
    # 旧版本响应必须被丢弃，而不是 model = data.model
    assert "if (seq !== syncSeq) return;" in APP_JS


def test_autolayout_has_cycle_guard():
    assert "modelGraphError" in APP_JS
    assert "visiting.has(id)" in APP_JS
    assert 'toast("无法自动排列：" + graphError' in APP_JS


def test_clipboard_has_fallback():
    assert "copyText" in APP_JS
    assert 'execCommand("copy")' in APP_JS


def test_drag_render_is_frame_throttled():
    assert "requestAnimationFrame" in APP_JS
    assert "scheduleDragRender" in APP_JS
    assert "updateGeometry" in APP_JS


def test_auth_token_support():
    assert 'X-FTA-Token' in APP_JS
    assert 'id="authModal"' in INDEX_HTML
    assert "url_for('static'" in INDEX_HTML


def test_no_hardcoded_relative_static_paths():
    # 统一使用 url_for，避免 /index.html、/templates/... 等路径下资源 404
    assert 'href="../static/style.css"' not in INDEX_HTML
    assert 'src="../static/app.js' not in INDEX_HTML
