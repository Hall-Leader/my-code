# -*- coding: utf-8 -*-
"""pytest 公共配置：把项目根目录加入 import 路径，并设置测试用环境变量。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 必须在导入 app / security 之前设置（这些上限在模块导入时读取）
os.environ["FTA_MAX_UPLOAD_MB"] = "2"
os.environ["FTA_MAX_IMAGE_PIXELS"] = "24000000"
os.environ["FTA_CALC_RATE_LIMIT"] = "10000"
os.environ["FTA_RECOGNIZE_RATE_LIMIT"] = "10000"
os.environ["FTA_RECOGNIZE_CONCURRENCY"] = "2"
os.environ.pop("FTA_API_TOKEN", None)
os.environ.pop("VLM_API_KEY", None)


@pytest.fixture()
def app_module():
    import app as app_module

    app_module.app.config.update(TESTING=True)
    return app_module


@pytest.fixture()
def client(app_module):
    # 不使用 with 上下文：多个 client 同时存在时不会嵌套 request context
    return app_module.app.test_client()


@pytest.fixture()
def client2(app_module):
    """第二个独立会话（不同 cookie），用于验证会话隔离。"""
    test_client = app_module.app.test_client()
    test_client.get("/api/model")
    return test_client


def api_json(client, method, path, payload=None, **kwargs):
    """辅助函数：以 JSON 方式调用接口。"""
    import json

    data = None
    headers = dict(kwargs.pop("headers", {}))
    if payload is not None:
        data = json.dumps(payload)
        headers["Content-Type"] = "application/json"
    return client.open(path, method=method, data=data, headers=headers, **kwargs)
