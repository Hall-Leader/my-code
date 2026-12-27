# 服务器部署说明

本程序为 B/S 架构。出于安全考虑，服务**默认只监听 `127.0.0.1`**，
需要其他终端访问时必须显式设置 `FTA_HOST=0.0.0.0`，并建议同时设置
`FTA_API_TOKEN`。更稳妥的做法是放在 Nginx / VPN / 内网网关之后。

```text
http://服务器IP:8000
```

---

## 一、部署方式总览

| 方式 | 适用环境 | 说明 |
|---|---|---|
| Docker | Linux / Windows Server | 推荐，最简单 |
| Linux + Waitress | Linux 服务器 | 传统部署，**单进程** |
| Windows + Waitress | Windows 服务器 | 双击脚本即可 |
| PyCharm / 开发服务器 | 本机调试 | 仅开发使用 |

> ⚠ 会话模型保存在单进程内存中（带版本号）。任何部署方式都**只能跑一个进程/worker**，
> 否则不同 worker 的会话模型互不可见。需要多实例扩展时，必须先把模型存储替换为
> Redis / 数据库等共享存储。

---

## 二、Docker 部署（推荐）

服务器已安装 Docker 时：

```bash
cd fault-tree-web

# 构建镜像（默认使用 requirements-lock.txt 锁定版本）
docker build -t fault-tree-web:1.0.1 .

# 启动容器：默认只绑定宿主机 127.0.0.1，外部无法直接访问
docker run -d \
  --name fault-tree-web \
  -p 127.0.0.1:8000:8000 \
  -e FTA_API_TOKEN=请改成足够长的随机字符串 \
  -e FTA_SECRET_KEY=请改成足够长的随机字符串 \
  --restart unless-stopped \
  fault-tree-web:1.0.1
```

需要局域网访问时，把端口映射改为 `-p 0.0.0.0:8000:8000`，并务必设置
`FTA_API_TOKEN`（否则任何人都能改模型、触发识图与计算）。

或使用 docker-compose：

```bash
# 默认只绑定 127.0.0.1
docker compose up -d

# 允许局域网访问 + 启用令牌
FTA_BIND=0.0.0.0 FTA_API_TOKEN=你的令牌 docker compose up -d
```

镜像特性：

- 使用非 root 用户（uid 10001）运行；
- 内置 `HEALTHCHECK`（轮询 `/api/health`）；
- 基础镜像固定为 `python:3.13-slim`，依赖优先使用 `requirements-lock.txt`；
  若目标平台缺少对应 wheel，可用：
  `docker build --build-arg REQUIREMENTS=requirements.txt -t fault-tree-web .`

启动后访问：

```text
http://服务器IP:8000
```

首次打开网页时，若启用了 `FTA_API_TOKEN`，页面会弹出“访问令牌”窗口。

---

## 三、Linux 服务器部署

### 1. 安装 Python 3.10+

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

### 2. 上传项目

把整个 `fault-tree-web` 目录上传到服务器，例如：

```text
/opt/fault-tree-web
```

### 3. 一键启动

```bash
cd /opt/fault-tree-web
chmod +x start-server-prod.sh
FTA_HOST=0.0.0.0 FTA_API_TOKEN=你的令牌 ./start-server-prod.sh
```

脚本会创建 venv、优先安装 `requirements-lock.txt` 并启动 Waitress。

### 4. 后台长期运行（推荐）

使用 systemd：

```ini
[Unit]
Description=Fault Tree Web
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/fault-tree-web
Environment=FTA_HOST=0.0.0.0
Environment=FTA_PORT=8000
Environment=FTA_API_TOKEN=请改成足够长的随机字符串
Environment=FTA_SECRET_KEY=请改成足够长的随机字符串
ExecStart=/opt/fault-tree-web/venv/bin/python server_prod.py
Restart=always

[Install]
WantedBy=multi-user.target
```

保存为：

```text
/etc/systemd/system/fault-tree-web.service
```

启动：

```bash
sudo systemctl daemon-reload
sudo systemctl enable fault-tree-web
sudo systemctl start fault-tree-web
sudo systemctl status fault-tree-web
```

### 5. 使用 Gunicorn（可选，必须单 worker）

```bash
source venv/bin/activate
pip install "gunicorn>=21,<24"
gunicorn -w 1 -b 127.0.0.1:8000 wsgi:application
```

> 不要使用 `-w 2` 及以上：会话模型在进程内存中，多 worker 会导致刷新后模型不一致。

---

## 四、Windows 服务器部署

1. 安装 Python 3.10+；
2. 把项目复制到服务器，例如：
   ```text
   D:\fault-tree-web
   ```
3. 双击：
   ```text
   start-server-prod.bat
   ```
4. 脚本会自动：
   - 创建虚拟环境 `venv`；
   - 优先按 `requirements-lock.txt` 安装依赖；
   - 用 Waitress 启动生产服务器（默认 `127.0.0.1`）。

需要局域网访问时，在启动前设置：

```bat
set FTA_HOST=0.0.0.0
set FTA_API_TOKEN=你的令牌
start-server-prod.bat
```

---

## 五、防火墙设置

### Linux

```bash
sudo ufw allow 8000/tcp
```

### Windows

管理员 CMD：

```bat
netsh advfirewall firewall add rule name="FaultTreeWeb8000" dir=in action=allow protocol=TCP localport=8000
```

> 仅在确实需要局域网访问时放行；能只放行特定网段更好。

---

## 六、环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `FTA_HOST` | `127.0.0.1` | 监听地址（安全默认，仅本机） |
| `FTA_PORT` | `8000` | 监听端口 |
| `FTA_THREADS` | `4` | Waitress 线程数 |
| `FTA_API_TOKEN` | 空 | 设置后所有 `/api` 接口需要令牌（`/api/health` 除外） |
| `FTA_SECRET_KEY` | 随机 | 会话 cookie 签名密钥；不设置则重启后会话重置 |
| `FTA_COOKIE_SECURE` | 空 | `1` 时 cookie 加 `Secure`（HTTPS 部署） |
| `FTA_MAX_UPLOAD_MB` | `20` | 上传大小上限 |
| `FTA_MAX_IMAGE_PIXELS` | `24000000` | 图片像素上限 |
| `FTA_RECOGNIZE_CONCURRENCY` | `2` | 识图并发上限 |
| `FTA_RECOGNIZE_RATE_LIMIT` | `12` | 识图每分钟每 IP 次数 |
| `FTA_CALC_RATE_LIMIT` | `120` | 计算每分钟每 IP 次数 |
| `FTA_MAX_NODES` / `FTA_MAX_EDGES` / `FTA_MAX_BASIC_EVENTS` | `500` / `2000` / `200` | 模型规模硬上限 |
| `FTA_MAX_CUT_SET_TERMS` | `20000` | 割集展开项数上限 |
| `FTA_MAX_COMBINATION_SETS` | `16` | 容斥集合数上限 |
| `FTA_SESSION_TTL` | `28800` | 会话模型保留时间（秒） |
| `FTA_MAX_SESSIONS` | `256` | 最多保留的会话数 |
| `FTA_LOG_LEVEL` | `INFO` | 日志级别 |

例如修改端口：

```bash
FTA_PORT=9000 python server_prod.py
```

Windows：

```bat
set FTA_PORT=9000
python server_prod.py
```

---

## 七、AI 识图模型

部署包已包含：

```text
models/yolo_fta_best.pt
```

但程序优先使用：

```text
RapidOCR + OpenCV
```

YOLO 仅作为 OpenCV 识别失败时的回退方案。

如果服务器不需要 YOLO，可以不安装 `ultralytics`，程序会自动使用 RapidOCR + OpenCV。

---

## 八、依赖说明

| 文件 | 用途 |
|---|---|
| `requirements.txt` | Web、图像处理、OCR 必需依赖（带上下界） |
| `requirements-server.txt` | Waitress 生产服务器依赖 |
| `requirements-lock.txt` | 已验证版本锁定（生产复现构建用） |

安装：

```bash
pip install -r requirements-lock.txt
```

或（无锁定文件 / 平台不兼容时）：

```bash
pip install -r requirements.txt -r requirements-server.txt
```

首次安装 RapidOCR 会下载 ONNX 模型到 Python 环境，属于正常现象。

---

## 九、目录上传内容

部署包已包含：

```text
app.py
security.py
fta_model.py
fta_algorithm.py
recognizer.py
wsgi.py
server_prod.py
requirements.txt
requirements-server.txt
requirements-lock.txt
templates/
static/
models/
start-server-prod.bat
start-server-prod.sh
Dockerfile
docker-compose.yml
tests/            # 可选，仅用于运行自动化测试
```

---

## 十、常见问题

### 其他终端打不开？

1. 默认只监听 `127.0.0.1`，需要显式设置 `FTA_HOST=0.0.0.0`；
2. 确认防火墙放行端口；
3. 其他终端地址必须是服务器**局域网/公网 IP**，不是 `127.0.0.1`；
4. 检查服务器与终端是否网络互通。

### 页面提示需要访问令牌？

服务器设置了 `FTA_API_TOKEN`，请向管理员索取，并在页面弹窗中填写。
令牌保存在浏览器 sessionStorage，关闭标签页后需要重新填写。

### 页面提示“请求过于频繁”（429）？

识图 / 计算接口有按 IP 的限流，稍后重试，或调整
`FTA_RECOGNIZE_RATE_LIMIT` / `FTA_CALC_RATE_LIMIT`。

### 提示“模型规模超出计算上限”？

故障树过大（节点/底事件/割集数量超过上限），请拆分模型或简化逻辑门，
或按需调整 `FTA_MAX_*` 环境变量（不建议调得过大，会导致单次计算长时间占用线程）。

### 端口被占用？

```bash
FTA_PORT=9000 python server_prod.py
```

### 提示缺少依赖？

```bash
pip install -r requirements.txt -r requirements-server.txt
```

或者：

```bash
python run.py --install
```
