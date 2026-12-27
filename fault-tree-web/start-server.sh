#!/usr/bin/env bash
# 一键启动（开发模式）：启动 Python 后端，轮询 /api/health 就绪后再打开浏览器。
# 对应代码审阅 第 14 项：固定 sleep 3 秒不足以覆盖 RapidOCR / ONNX 首次加载。
set -u
cd "$(dirname "$0")"

PORT="${FTA_PORT:-8000}"
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  else
    PYTHON=python
  fi
fi

if ! "$PYTHON" -c "import flask, numpy, cv2, rapidocr_onnxruntime" >/dev/null 2>&1; then
  echo "检测到缺少运行库，请先执行：$PYTHON run.py --install"
  echo "（仍将尝试启动；若启动失败请先安装依赖。）"
fi

echo "正在启动后端服务（端口 ${PORT}）..."
"$PYTHON" run.py &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' INT TERM

# 循环等待服务真正可用，最多 60 秒
READY=0
TRIES=0
while [ "$TRIES" -lt 60 ]; do
  TRIES=$((TRIES + 1))
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "[ERROR] 60 秒内无法访问 http://127.0.0.1:${PORT}/api/health"
  echo "请查看上方日志；若缺少依赖请运行：$PYTHON run.py --install"
  exit 1
fi

echo "服务已就绪：http://127.0.0.1:${PORT}"
case "$(uname -s)" in
  Darwin) open "http://127.0.0.1:${PORT}" ;;
  *) xdg-open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true ;;
esac
wait "$SERVER_PID"
