# 网页版故障树计算程序（FreeFta 一致性内核）

基于 B/S 架构的联网故障树分析程序：

- 前端：HTML / CSS / JavaScript + SVG 可视化建模
- 后端：Python Flask
- 计算：逐段移植 FreeFta V1.3 反编译源码
- AI 识图：RapidOCR + OpenCV + 本地 YOLOv8 回退模型
- 访问方式：浏览器访问 `http://127.0.0.1:8000`（默认仅本机；局域网访问见第 3 节）

---

## 1. 在 PyCharm 中运行

1. 用 PyCharm 打开本目录；
2. 首次运行安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

   或：

   ```bash
   python run.py --install
   ```

3. 打开 `app.py`，右键 → Run / Debug；
   Windows 也可直接双击 `start-server.bat`，会自动启动并在 `/api/health` 就绪后打开浏览器；
4. 浏览器访问：

   ```text
   http://127.0.0.1:8000
   ```

## 2. 依赖

| 依赖 | 用途 |
|---|---|
| flask | Web 后端 |
| numpy / opencv-python-headless | 图像处理与几何识别 |
| pillow | 图片解码 |
| rapidocr_onnxruntime | 本地 OCR 文字识别 |
| waitress | 生产服务器（`requirements-server.txt`） |
| ultralytics（可选） | 本地 YOLOv8 检测模型回退 |

- `requirements.txt` / `requirements-server.txt`：带上下界的开发依赖；
- `requirements-lock.txt`：已验证版本锁定（生产复现构建用）；
- `python run.py --install` 会同时安装 `requirements.txt` 与 `requirements-server.txt`。

缺少必需依赖时，`python run.py` 会列出缺失项并暂停，等待安装后输入“继续”。

可选视觉大模型配置：

```bat
set VLM_API_KEY=你的key
set VLM_BASE_URL=https://api.openai.com/v1
set VLM_MODEL=gpt-4o-mini
```

## 3. 访问控制与安全默认（重要）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `FTA_HOST` | `127.0.0.1` | 监听地址；**默认只有本机能访问** |
| `FTA_PORT` | `8000` | 监听端口 |
| `FTA_THREADS` | `4` | Waitress 线程数（生产模式） |
| `FTA_API_TOKEN` | 空 | 设置后所有 `/api` 接口都需要令牌（`/api/health` 除外） |
| `FTA_SECRET_KEY` | 随机 | 会话 cookie 签名密钥；不设置则重启后会话模型重置 |
| `FTA_COOKIE_SECURE` | 空 | 设为 `1` 时 cookie 带 `Secure`（HTTPS 部署） |
| `FTA_MAX_UPLOAD_MB` | `20` | 单次上传大小上限 |
| `FTA_MAX_IMAGE_PIXELS` | `24000000` | 图片像素总数上限（约 2400 万像素） |
| `FTA_RECOGNIZE_CONCURRENCY` | `2` | 同时进行的识图任务数上限 |
| `FTA_RECOGNIZE_RATE_LIMIT` | `12` | 每 IP 每分钟识图次数上限 |
| `FTA_CALC_RATE_LIMIT` | `120` | 每 IP 每分钟计算次数上限 |
| `FTA_MAX_NODES` / `FTA_MAX_EDGES` / `FTA_MAX_BASIC_EVENTS` | `500` / `2000` / `200` | 模型规模硬上限 |
| `FTA_MAX_CUT_SET_TERMS` | `20000` | 割集展开项数上限 |
| `FTA_MAX_COMBINATION_SETS` | `16` | 容斥原理集合数上限（项数 2^n-1） |

**局域网 / 服务器访问**（不建议直接暴露公网）：

```bat
set FTA_HOST=0.0.0.0
set FTA_API_TOKEN=请改成足够长的随机字符串
python server_prod.py
```

此时其他终端访问 `http://服务器IP:8000`，页面首次打开会要求填写访问令牌。
更安全的做法是放在 Nginx / VPN / 内网网关之后，只让可信网段访问。

**模型隔离说明**：每个浏览器会话（签名 cookie）拥有独立模型，模型保存在
**单进程内存**中并带版本号，旧版本请求会被拒绝（HTTP 409）。因此：

- 适合单机 / 小团队单实例部署；
- **不要使用多 worker**（例如 `gunicorn -w 2`），否则各 worker 的会话模型互不可见；
- 需要多用户、多实例共享时，应先把模型存储替换为数据库或 Redis。

## 4. 使用流程

1. 上传故障树结构图片；
2. AI 自动识别事件、逻辑门与连线，并在网页 SVG 画布建模；
3. 图片缺少底事件概率时，弹窗逐个补录；
4. 可在网页上移动、添加、删除、重命名节点，右键修改概率和逻辑门；
5. 点击功能按钮，计算结果显示在网页下方，文本可复制；
6. 支持将故障树模型导出为 PNG/SVG 图片，将单条或全部计算结果导出为 TXT。

## 5. 项目结构

| 文件/目录 | 说明 |
|---|---|
| `app.py` | Flask 主程序、API 路由、认证/限流、统一异常处理、结果排版 |
| `security.py` | API Token、会话签名、按会话模型存储（含版本号）、限流、资源上限 |
| `fta_model.py` | 故障树 JSON 模型、严格校验与规模上限 |
| `fta_algorithm.py` | FreeFta 一致性核心算法 + 计算量硬上限 |
| `recognizer.py` | AI 识图：RapidOCR + OpenCV + YOLO 回退，图片/图元数量限制 |
| `templates/index.html` | 前端页面结构（含访问令牌弹窗） |
| `static/style.css` | 前端样式 |
| `static/app.js` | SVG 画布、编辑交互、弹窗、结果展示与导出 |
| `static/sample_tree.png` | 内置 AI 识图示例图片 |
| `models/yolo_fta_best.pt` | 微调后的 YOLOv8 本地检测模型 |
| `run.py` | 依赖检测与启动器（`--install` 同时安装两组依赖） |
| `start-server.bat` | Windows 一键启动，健康检查通过后打开浏览器 |
| `start-server.sh` | Linux/macOS 启动脚本（轮询 `/api/health`） |
| `start_backend_hidden.vbs` | Windows 后台隐藏启动（自动定位 venv / 内置 Python） |
| `requirements*.txt` | 依赖清单与锁定版本 |
| `tests/` | pytest 自动化测试（模型 / 算法 / API / 识图 / 前端静态检查） |

## 6. 与 FreeFta 算法对应关系

- 布尔表达式：`GetBooleanExpressionString`，`+`=或门、`*`=与门；
- 最小割集：`GetCutSets` + `AddTohashSetCutSets`（吸收律）+ `CutSetComparer` 排序；
- 最小径集：`CreateSuccessTopEvent` 对偶树后再求最小割集；
- 顶事件概率：`GetTopEventProbility`，割集/径集较少者做容斥原理精确展开；
- 概率重要度：`CalculateProbilityImportanceDegree`，对容斥多项式形式求导；
- 临界重要度：`CalculateCriticalImportanceDegree`，`q_i / P(T) × I_g(i)`；
- 结构重要度：`CalculateStructureImportanceDegree` 定性比较链逐行移植；
- 概率使用与 C# decimal 一致的定点舍入规则。

## 7. REST API

所有 `/api/*` 接口在设置 `FTA_API_TOKEN` 后都需要请求头
`X-FTA-Token: <token>` 或 `Authorization: Bearer <token>`（`/api/health` 除外）。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 网页前端 |
| GET | `/api/health` | 健康检查（公开，含认证开关与资源上限） |
| GET | `/api/model` | 获取当前会话模型（含 `version`） |
| POST | `/api/model` | 保存模型；需携带 `base_version`，旧版本返回 409 |
| POST | `/api/demo` | 载入示例故障树 |
| POST | `/api/recognize` | 上传图片识别（大小/像素/并发/频率均受限） |
| POST | `/api/calculate/cutsets` | 割集 + 最小割集 |
| POST | `/api/calculate/mincutsets` | 最小割集 |
| POST | `/api/calculate/topprobability` | 顶事件发生概率 |
| POST | `/api/calculate/structure` | 底事件结构重要度 |
| POST | `/api/calculate/probimportance` | 底事件概率重要度 |
| POST | `/api/calculate/criticalimportance` | 底事件关键重要度 |
| POST | `/api/calculate/truthtable` | 哈希真值表/真值表 |

计算接口请求体为 `{"model": {...}, "version": <当前版本号>}`；
不传 `model` 时使用当前会话已保存的模型。

## 8. 内置验证基准

示例：`T = X1*X2 + X3*X4`，`q1=0.10, q2=0.20, q3=0.30, q4=0.40`

- 最小割集：`X1*X2`、`X3*X4`
- 最小径集：`X1*X3`、`X1*X4`、`X2*X3`、`X2*X4`
- 顶事件概率：`0.1376`
- 概率重要度：`X3=0.392, X4=0.294, X1=0.176, X2=0.088`
- 关键重要度：`X3=0.854651…, X4=0.854651…, X1=0.127906…, X2=0.127906…`
- 结构重要度链：`I(X4)=I(X3)=I(X2)=I(X1)`

以上基准已固化为自动化测试（见第 10 节），修改算法后应先跑测试。

## 9. 导出功能

- 故障树模型导出：支持 PNG / SVG，用户可在工具栏选择格式；
- 计算结果导出：支持单条结果 TXT 或全部结果 TXT；
- 导出均在浏览器端完成，自动带时间戳命名，不产生服务器临时文件；
- 复制结果：HTTPS / localhost 使用 Clipboard API，普通 HTTP 局域网访问自动降级为
  `textarea + execCommand("copy")`。

## 10. 自动化测试

```bash
pip install pytest
python -m pytest
```

覆盖内容：

- `tests/test_model.py`：空模型、重复 id、多父节点、环、孤立节点、非法坐标/概率/编号、共因事件、规模上限；
- `tests/test_algorithm.py`：README 基准（割集/径集/概率/重要度/结构链）与计算量上限；
- `tests/test_api.py`：非法 JSON / 坐标 / 编号返回 400，超大图片 413，识图异常不外泄，
  API Token 认证、会话隔离、版本冲突、限流；
- `tests/test_recognizer.py`：图片真实 MIME、OCR 回退坐标、像素上限；
- `tests/test_frontend_static.py`：前端 XSS/同步竞态/环检测/剪贴板降级等修复的静态回归检查。

FreeFta 原版下载与手册：<https://www.jacloud.cn/freefta/pages/legacy-download.html>
