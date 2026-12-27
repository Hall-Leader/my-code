# -*- coding: utf-8 -*-
"""
WSGI 入口文件。

Linux / macOS（gunicorn，**必须单 worker**）：
    gunicorn -w 1 -b 127.0.0.1:8000 wsgi:application

Windows（waitress）：
    waitress-serve --listen=127.0.0.1:8000 wsgi:application

⚠ 重要（对应代码审阅 第 1、2 项）：
  - 默认只监听 127.0.0.1；需要局域网访问时显式改为 0.0.0.0，
    并建议同时设置 FTA_API_TOKEN。
  - 会话模型保存在**单进程内存**中，多 worker 会导致不同 worker
    看到不同的模型。如需多进程，请先接入 Redis/数据库等共享存储。
"""
from app import app as application
