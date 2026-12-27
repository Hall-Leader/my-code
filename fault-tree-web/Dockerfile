# 网页版故障树计算程序 - Docker 镜像
# 固定次要版本，避免基础镜像漂移（对应代码审阅 第 15 项）。
# 如需完全不可变的镜像，可在构建机执行 `docker inspect python:3.13-slim`
# 取得 digest 后写成：FROM python:3.13-slim@sha256:<digest>
FROM python:3.13-slim

# OpenCV / RapidOCR 运行所需的系统库（不安装 curl/wget 等非必需工具）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 依赖安装：默认使用锁定版本；若目标平台缺少对应 wheel，
# 可用 --build-arg REQUIREMENTS=requirements.txt 退回上下界约束。
ARG REQUIREMENTS=requirements-lock.txt
COPY requirements.txt requirements-server.txt requirements-lock.txt ./
RUN pip install --no-cache-dir -r ${REQUIREMENTS}

# 复制程序文件
COPY . .

# 创建非 root 用户运行服务（对应代码审阅 第 16 项）
RUN groupadd --system --gid 10001 fta \
    && useradd --system --uid 10001 --gid fta --home-dir /app --shell /usr/sbin/nologin fta \
    && mkdir -p /app/logs \
    && chown -R fta:fta /app
USER fta

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FTA_HOST=0.0.0.0 \
    FTA_PORT=8000 \
    FTA_THREADS=4

EXPOSE 8000

# 容器内健康检查（/api/health 不需要令牌）
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["python", "server_prod.py"]
