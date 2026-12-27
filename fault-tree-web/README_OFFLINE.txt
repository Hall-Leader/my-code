网页版故障树计算程序 - 完全离线版
================================

本目录已经内置：
- Windows 64 位 Python 运行环境：python\
- Flask / Waitress / NumPy / OpenCV / RapidOCR / ONNX Runtime 等依赖
- RapidOCR 本地 OCR 模型
- 本地 YOLO 权重文件 models\yolo_fta_best.pt（可选，本离线包不包含 ultralytics/torch）

启动方法（Windows）：
1. 解压整个 fault-tree-web 目录；
2. 双击 start-server-offline.bat；
3. 浏览器访问 http://127.0.0.1:8000 。

说明：
- 运行时不访问互联网；
- FTA_OFFLINE=1 会强制使用本地 RapidOCR + OpenCV，不调用在线视觉大模型；
- 出于安全考虑，服务默认只监听本机 127.0.0.1（其他终端无法访问）。
  如需局域网其他终端访问，请在启动前设置：
      set FTA_HOST=0.0.0.0
      set FTA_API_TOKEN=自定义访问令牌
  然后运行 start-server-offline.bat，其他终端使用 http://本机IP:8000 访问，
  首次打开页面需要填写上面的访问令牌；
- 如服务器有防火墙，请放行 8000 端口（仅在确实需要局域网访问时）。
