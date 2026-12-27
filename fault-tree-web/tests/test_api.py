# -*- coding: utf-8 -*-
"""
API 测试（对应代码审阅 第五节“API 测试”）。

覆盖：非法 JSON / 非法坐标 / 非法事件编号 -> 400，超大图片 -> 413，
识图异常不外泄内部信息，API Token 认证，会话隔离，模型版本冲突，
以及计算量上限返回 400 而不是 500。
"""
from __future__ import annotations

import copy
import io
import json

import pytest

import fta_algorithm as algo
from fta_model import make_demo_model
from security import RateLimiter


def _demo() -> dict:
    return copy.deepcopy(make_demo_model())


def _post_json(client, path, payload):
    return client.post(path, data=json.dumps(payload), content_type="application/json")


def _model_payload(client):
    resp = client.get("/api/model")
    assert resp.status_code == 200
    data = resp.get_json()
    return data["model"], data["version"]


def test_health_is_public(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["auth"]["required"] is False
    assert data["limits"]["max_upload_mb"] == 2


def test_get_model_defaults_to_demo(client):
    resp = client.get("/api/model")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["version"] >= 1
    assert any(n["type"] == "top" for n in data["model"]["nodes"])


def test_post_model_increments_version(client):
    model, version = _model_payload(client)
    resp = _post_json(client, "/api/model", {"model": model, "base_version": version})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["version"] == version + 1


def test_stale_version_is_rejected(client):
    model, version = _model_payload(client)
    first = _post_json(client, "/api/model", {"model": model, "base_version": version})
    assert first.status_code == 200
    stale = _post_json(client, "/api/model", {"model": model, "base_version": version})
    assert stale.status_code == 409
    data = stale.get_json()
    assert data["conflict"] is True
    assert data["version"] == version + 1


def test_invalid_json_returns_400(client):
    resp = client.post("/api/model", data="not a json", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["ok"] is False


def test_invalid_coordinate_returns_400(client):
    model, _version = _model_payload(client)
    for node in model["nodes"]:
        if node["type"] == "basic":
            node["x"] = "abc"
            break
    resp = _post_json(client, "/api/model", {"model": model})
    assert resp.status_code == 400
    assert "不是有效数字" in resp.get_json()["error"]


def test_invalid_event_id_returns_400(client):
    model, _version = _model_payload(client)
    for node in model["nodes"]:
        if node["type"] == "basic":
            node["event_id"] = "Xfoo"
            break
    resp = _post_json(client, "/api/model", {"model": model})
    assert resp.status_code == 400
    assert "底事件编号不合法" in resp.get_json()["error"]


def test_oversized_upload_returns_413(client):
    blob = b"x" * (3 * 1024 * 1024)  # 超过测试用 2MB 上限
    resp = client.post(
        "/api/recognize",
        data={"image": (io.BytesIO(blob), "big.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 413
    assert "过大" in resp.get_json()["error"]


def test_recognize_bad_image_returns_422(client):
    resp = client.post(
        "/api/recognize",
        data={"image": (io.BytesIO(b"definitely-not-an-image"), "a.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 422
    data = resp.get_json()
    assert data["ok"] is False
    assert "图片识别失败" in data["error"]


def test_recognize_internal_error_does_not_leak(client, app_module, monkeypatch):
    def boom(_data):
        raise RuntimeError("secret C:/private/token=abcd")

    monkeypatch.setattr(app_module, "recognize_fault_tree_image", boom)
    resp = client.post(
        "/api/recognize",
        data={"image": (io.BytesIO(b"xx"), "a.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 422
    body = resp.get_data(as_text=True)
    assert "secret" not in body
    assert "private" not in body
    assert "错误编号" in body


def test_calculate_top_probability(client):
    model, _version = _model_payload(client)
    resp = _post_json(client, "/api/calculate/topprobability", {"model": model})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert "0.1376" in data["text"]


def test_calculate_without_body_uses_session_model(client):
    resp = client.post("/api/calculate/mincutsets")
    assert resp.status_code == 200
    assert "X1*X2" in resp.get_json()["text"]


def test_calculate_complexity_limit_returns_400(client, monkeypatch):
    monkeypatch.setattr(algo, "MAX_COMBINATION_SETS", 1)
    model, _version = _model_payload(client)
    resp = _post_json(client, "/api/calculate/topprobability", {"model": model})
    assert resp.status_code == 400
    assert "上限" in resp.get_json()["error"]


def test_unknown_api_returns_json_404(client):
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert resp.get_json()["ok"] is False


def test_api_token_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("FTA_API_TOKEN", "s3cret-token")
    # /api/health 仍然公开（启动脚本 / 健康检查需要）
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/model").status_code == 401

    ok = client.get("/api/model", headers={"X-FTA-Token": "s3cret-token"})
    assert ok.status_code == 200
    bearer = client.get("/api/model", headers={"Authorization": "Bearer s3cret-token"})
    assert bearer.status_code == 200


def test_sessions_are_isolated(client, client2):
    model, _version = _model_payload(client)
    # 客户端 1 删掉一个底事件后保存
    model = copy.deepcopy(model)
    model["nodes"] = [n for n in model["nodes"] if n.get("event_id") != "X4"]
    model["edges"] = [e for e in model["edges"] if e["to"] != "X4" and e["from"] != "X4"]
    saved = _post_json(client, "/api/model", {"model": model})
    assert saved.status_code == 200

    own = client.get("/api/model").get_json()
    other = client2.get("/api/model").get_json()
    assert len([n for n in own["model"]["nodes"] if n["type"] == "basic"]) == 3
    assert len([n for n in other["model"]["nodes"] if n["type"] == "basic"]) == 4


def test_calculate_rate_limit(client, app_module, monkeypatch):
    monkeypatch.setattr(app_module, "CALC_LIMITER", RateLimiter(limit=1, window_seconds=60))
    model, _version = _model_payload(client)
    first = _post_json(client, "/api/calculate/mincutsets", {"model": model})
    assert first.status_code == 200
    second = _post_json(client, "/api/calculate/mincutsets", {"model": model})
    assert second.status_code == 429
    assert "过于频繁" in second.get_json()["error"]
