#!/usr/bin/env bash
# Linux / macOS 生产服务器启动脚本
# 安全默认：只监听 127.0.0.1；需要局域网访问时显式设置 FTA_HOST=0.0.0.0，
# 并建议同时设置 FTA_API_TOKEN（对应代码审阅 第 1 项）。
set -u
cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "[1/3] 创建虚拟环境 venv"
    python3 -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate

echo "[2/3] 安装依赖"
if [ -f requirements-lock.txt ]; then
    echo "  使用锁定版本 requirements-lock.txt"
    pip install -r requirements-lock.txt || {
        echo "  锁定版本安装失败（可能缺少对应平台的 wheel），改用上下界约束"
        pip install -r requirements.txt -r requirements-server.txt
    }
else
    pip install -r requirements.txt -r requirements-server.txt
fi

echo "[3/3] 启动生产服务器（单进程，请勿配置多 worker）"
export FTA_HOST="${FTA_HOST:-127.0.0.1}"
export FTA_PORT="${FTA_PORT:-8000}"
exec python server_prod.py
