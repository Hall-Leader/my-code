# -*- coding: utf-8 -*-
"""
生产环境启动脚本（跨平台）。

使用 Waitress 作为 WSGI 服务器：
    python server_prod.py

环境变量：
    FTA_HOST       监听地址，默认 127.0.0.1（安全默认，只允许本机访问）
    FTA_PORT       监听端口，默认 8000
    FTA_THREADS    线程数，默认 4
    FTA_API_TOKEN  可选，设置后所有 /api 接口都需要令牌（/api/health 除外）

说明（对应代码审阅 第 1、2 项）：
    - 默认只监听回环地址；需要局域网访问时显式设置 FTA_HOST=0.0.0.0，
      并建议同时设置 FTA_API_TOKEN；
    - 模型按浏览器会话隔离并带版本号，全部保存在**单进程内存**中。
      因此请勿使用多 worker（如 gunicorn -w 2），否则各 worker 的会话
      模型互不可见，详见 README_DEPLOY.md。
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

from waitress import serve

from app import AUTH, app


def main() -> None:
    host = (os.environ.get("FTA_HOST") or "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.environ.get("FTA_PORT", "8000"))
    except (TypeError, ValueError):
        print("FTA_PORT 不是有效端口，已回退 8000")
        port = 8000
    try:
        threads = max(1, int(os.environ.get("FTA_THREADS", "4")))
    except (TypeError, ValueError):
        threads = 4

    loopback = host in ("127.0.0.1", "localhost", "::1")
    print("=" * 68)
    print("  网页版故障树计算程序 - 生产服务器")
    print("=" * 68)
    print(f"  监听地址：http://{host}:{port}")
    print(f"  线程数：  {threads}")
    if loopback:
        print("  当前仅允许本机访问（安全默认）。")
        print("  如需局域网访问：设置 FTA_HOST=0.0.0.0，并建议设置 FTA_API_TOKEN。")
    else:
        print("  其他终端可通过本机 IP 和端口访问。")
        if not AUTH.required:
            print("  ⚠ 未启用 FTA_API_TOKEN：请只在可信内网使用，勿直接暴露到公网。")
        else:
            print("  已启用 API 令牌：首次访问需在页面中填写令牌。")
    print("  提示：本服务使用单进程内存保存会话模型，请勿配置多 worker。")
    print("=" * 68)

    serve(app, host=host, port=port, threads=threads)


if __name__ == "__main__":
    main()
