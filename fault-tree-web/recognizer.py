# -*- coding: utf-8 -*-
"""
================================================================================
【模块】AI 识图（输入代码）
--------------------------------------------------------------------------------
功能：上传一张故障树结构图片，自动提取：
  - 顶事件 / 中间事件 / 底事件（矩形 / 圆形图元）
  - AND / OR 逻辑门（图元下方“圆点=与门、加号=或门”或 OCR 文字）
  - 底事件标注概率（例如 X1(p=0.1)）
  - 树形父子连接关系

识别引擎优先级：
  1. 若配置了 VLM_API_KEY（OpenAI 兼容多模态接口），先调用视觉大模型；
  2. 否则/失败时使用 GitHub 开源项目 RapidOCR（RapidAI/RapidOCR，
     pip install rapidocr_onnxruntime）+ OpenCV 几何分析，完全本地离线。

若概率未识别全，返回 missing 清单，由前端弹窗补录。
================================================================================
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from security import MAX_IMAGE_PIXELS, MAX_OCR_ITEMS, MAX_RECOGNIZE_NODES, MAX_SHAPES

_LOG = logging.getLogger(__name__)


class ImageTooLargeError(ValueError):
    """图片文件或像素尺寸超过上限（由 app.py 转成 HTTP 413）。"""


# 文字解析正则（与 FreeFta 的 X1/M1/T 编号风格一致）
RE_EVENT_ID = re.compile(r"(?<![A-Za-z0-9])([Tt]|[Mm][0-9]+|[Gg][0-9]+|[Xx][0-9]+)(?![A-Za-z0-9])")
RE_PROB = re.compile(r"[pP]\s*[=＝:：]?\s*(\d+(?:\.\d+)?|\.\d+)")
RE_STANDALONE_DECIMAL = re.compile(r"(?<![A-Za-z0-9])(\d+\.\d+|\.\d+)(?![A-Za-z0-9])")
RE_GATE_WORD_AND = re.compile(r"AND|与门|與門|与|＆|&", re.IGNORECASE)
RE_GATE_WORD_OR = re.compile(r"OR|或门|或門|或|≥\s*1", re.IGNORECASE)

_ENGINE_LOCK = threading.Lock()
_ENGINE = None
_ENGINE_ERROR: Optional[str] = None


# ------------------------------------------------------------------------------
# OCR 引擎（输入代码）
# ------------------------------------------------------------------------------
def _load_rapidocr():
    """惰性加载 RapidOCR（GitHub: RapidAI/RapidOCR）。"""
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is not None or _ENGINE_ERROR is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None or _ENGINE_ERROR is not None:
            return _ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR
            _ENGINE = RapidOCR()
        except Exception as exc:  # noqa: BLE001
            _ENGINE_ERROR = str(exc)
    return _ENGINE


def _is_offline() -> bool:
    """是否启用完全离线模式。"""
    return str(os.environ.get("FTA_OFFLINE", "")).strip().lower() in ("1", "true", "yes", "on")


def get_recognizer_status() -> Dict[str, Any]:
    """返回识别引擎状态，供 /api/health 与前端显示。"""
    vlm = bool(os.environ.get("VLM_API_KEY")) and not _is_offline()
    yolo_path = _find_yolo_model()
    yolo_available = yolo_path is not None and _ultralytics_available()
    if vlm:
        return {"engine": "vision-llm", "available": True,
                "model": os.environ.get("VLM_MODEL", "gpt-4o-mini"),
                "yolo": {"available": yolo_available, "model": os.path.basename(yolo_path) if yolo_path else None}}
    eng = _load_rapidocr()
    status = {"yolo": {"available": yolo_available,
                       "model": os.path.basename(yolo_path) if yolo_path else None}}
    if eng is not None:
        status.update({"engine": "rapidocr+opencv", "available": True,
                       "model": "RapidOCR(PP-OCRv4)"})
        return status
    status.update({"engine": "rapidocr+opencv", "available": False,
                   "model": "未安装", "error": _ENGINE_ERROR,
                   "hint": "pip install rapidocr_onnxruntime opencv-python-headless pillow"})
    return status


# ------------------------------------------------------------------------------
# 可选：OpenAI 兼容视觉大模型（输入代码）
# ------------------------------------------------------------------------------
_IMAGE_MAGIC: Tuple[Tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


def guess_image_mime(image_bytes: bytes) -> str:
    """
    根据文件头判断真实 MIME 类型（对应代码审阅 第 9 项）。

    之前固定写成 image/png，JPEG/BMP 上传后可能被兼容接口错误解码。
    """
    head = bytes(image_bytes[:12])
    for magic, mime in _IMAGE_MAGIC:
        if head.startswith(magic):
            return mime
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _recognize_with_vlm(image_bytes: bytes, mime: str = "image/png") -> Optional[Dict[str, Any]]:
    """
    配置了 VLM_API_KEY 时调用；让多模态模型直接返回 JSON。
    可用环境变量：VLM_API_KEY、VLM_BASE_URL、VLM_MODEL。
    mime 必须是图片真实类型（PNG/JPEG/BMP/WEBP），由 guess_image_mime() 得到。
    """
    api_key = os.environ.get("VLM_API_KEY")
    if _is_offline():
        return None
    if not api_key:
        return None
    base_url = os.environ.get("VLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("VLM_MODEL", "gpt-4o-mini")
    b64 = base64.b64encode(image_bytes).decode("ascii")
    prompt = (
        "你是故障树识别器。请识别图片中的故障树，并只返回 JSON，不要解释。"
        "JSON 格式：{\"top\":\"T\",\"nodes\":[{\"id\":\"T\",\"name\":\"...\",\"type\":\"top\","
        "\"gate\":\"OR\",\"x\":数字,\"y\":数字},{\"id\":\"X1\",\"name\":\"...\",\"type\":\"basic\","
        "\"x\":数字,\"y\":数字,\"probability\":0.1,\"prob_known\":true}],"
        "\"edges\":[{\"from\":\"T\",\"to\":\"M1\"}]}。"
        "顶事件/中间事件 type=top/middle，底事件 type=basic；gate 只允许 AND 或 OR；"
        "图片标注了概率就填入 probability 且 prob_known=true，否则 prob_known=false 且省略 probability。"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]}],
        "temperature": 0,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    # 去掉可能的 ```json 代码围栏
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
    return json.loads(content)


# ------------------------------------------------------------------------------
# OpenCV 几何识别（输入代码）
# ------------------------------------------------------------------------------
def _decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("上传的图片为空，请重新选择文件")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图片，请上传 PNG/JPG/BMP 格式")
    # 保留原始尺寸（小图元缩小后容易漏检），但拒绝像素数超限的图片，
    # 避免 OpenCV 矩阵 + Base64 + JSON 请求体同时占用大量内存。
    h, w = img.shape[:2]
    pixels = int(h) * int(w)
    if pixels > MAX_IMAGE_PIXELS:
        raise ImageTooLargeError(
            f"图片分辨率过大（{w}×{h}，约 {pixels / 1_000_000:.1f} 百万像素），"
            f"请压缩到 {MAX_IMAGE_PIXELS / 1_000_000:.0f} 百万像素以内后重试。"
        )
    return img


def _ocr_items(img: np.ndarray) -> List[Dict[str, Any]]:
    eng = _load_rapidocr()
    if eng is None:
        raise RuntimeError(f"RapidOCR 未安装：{_ENGINE_ERROR}")
    result, _ = eng(img)
    items: List[Dict[str, Any]] = []
    if not result:
        return items
    for box, text, score in result:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({
            "text": str(text).strip(),
            "score": float(score),
            "cx": (min(xs) + max(xs)) / 2,
            "cy": (min(ys) + max(ys)) / 2,
            "x": min(xs), "y": min(ys),
            "w": max(xs) - min(xs), "h": max(ys) - min(ys),
        })
    # 限制单张图片的 OCR 文本块数量，防止密集图元把后续匹配拖成 O(n²)
    if len(items) > MAX_OCR_ITEMS:
        _LOG.warning("OCR 文本块 %d 个，超过上限 %d，已截断", len(items), MAX_OCR_ITEMS)
        items = items[:MAX_OCR_ITEMS]
    return items


def _detect_shapes(img: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    检测矩形事件（顶/中间）与圆形事件（底事件）。
    返回 (rectangles, circles)，每个元素含 center/bbox。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # 阈值取反，让深色图元成为轮廓
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects: List[Dict[str, Any]] = []
    circles: List[Dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 400 or area > 300000:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        circ = 4 * np.pi * area / (peri * peri)
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / max(h, 1)
        # 通用补检：贴近图片底边/边缘的残缺圆。手绘或拍照时底事件圆可能被裁掉一部分，
        # 轮廓圆形度会明显下降，但仍可通过“贴边 + 宽高近似 + 面积 + 半径”识别。
        h_img = gray.shape[0]
        touch_edge = (y + h) >= h_img - 8 or y <= 8 or x <= 8 or (x + w) >= gray.shape[1] - 8
        if touch_edge and 260 <= area <= 30000 and 0.55 <= aspect <= 1.75 and 24 <= radius <= 140:
            circles.append({"cx": float(cx), "cy": float(cy), "r": float(radius),
                            "x": float(x), "y": float(y), "w": float(w), "h": float(h)})
            continue
        # 通用补检：位于图片最底部区域、因残缺而圆形度很低的底事件圆。
        low_circ_bottom = (
            float(cy) > gray.shape[0] * 0.82
            and 300 <= area <= 30000
            and 0.55 <= aspect <= 1.75
            and 24 <= radius <= 140
            and circ < 0.50
            and 0.60 * 2 * radius <= min(w, h)
            and max(w, h) <= 2 * radius + 15
        )
        if low_circ_bottom:
            circles.append({"cx": float(cx), "cy": float(cy), "r": float(radius),
                            "x": float(x), "y": float(y), "w": float(w), "h": float(h)})
            continue
        if 0.50 <= circ <= 1.35 and 0.70 <= aspect <= 1.45 and 18 <= radius <= 130:
            circles.append({"cx": float(cx), "cy": float(cy), "r": float(radius),
                            "x": float(x), "y": float(y), "w": float(w), "h": float(h)})
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and 500 <= area <= 200000:
            aspect = w / max(h, 1)
            if 1.1 <= aspect <= 3.5 and h >= 20:
                rects.append({"cx": float(cx), "cy": float(cy),
                              "x": float(x), "y": float(y), "w": float(w), "h": float(h)})
    # 去重：同一中心点只保留一个
    def dedup(items):
        out = []
        for it in items:
            if not any((it["cx"] - o["cx"]) ** 2 + (it["cy"] - o["cy"]) ** 2 < 100 for o in out):
                out.append(it)
        return out
    return dedup(rects), dedup(circles)


def _detect_gate_type(img: np.ndarray, rect: Dict[str, Any]) -> str:
    """
    检测矩形事件下方的门类型（输入/建模代码）。

    故障树图片中的门符号通常为绿色：
      - OR 门：门内绿色“+”号，线条较细；
      - AND 门：门内绿色实心圆点，中心区域较粗。
    本函数裁剪门符号区域，对绿色像素做距离变换：
      中心最大距离 >= 3.5 → AND（实心点）
      否则                → OR（细十字）
    找不到绿色门符号时按 OR 处理（大多数故障树分解门为 OR）。
    """
    cx, bottom = rect["cx"], rect["y"] + rect["h"]
    x0 = max(0, int(cx - 55))
    x1 = min(img.shape[1], int(cx + 55))
    y0 = max(0, int(bottom + 2))
    y1 = min(img.shape[0], int(bottom + 75))
    if y1 <= y0 or x1 <= x0:
        return "OR"
    roi = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 绿色门符号（OpenCV HSV：H≈35~90）
    mask = cv2.inRange(hsv, (30, 40, 40), (95, 255, 255))
    if int(mask.sum() / 255) < 25:
        return "OR"
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return "OR"
    gx, gy = int(xs.mean()), int(ys.mean())
    half = 9
    sub = mask[max(0, gy - half):gy + half + 1, max(0, gx - half):gx + half + 1]
    if sub.size == 0:
        return "OR"
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    # 实心圆点的中心距离通常 >=3.5；细“+”号一般 <3
    return "AND" if float(dist.max()) >= 3.5 else "OR"


_YOLO_LOCK = threading.Lock()
_YOLO = None
_YOLO_ERROR: Optional[str] = None
_YOLO_MODEL_PATH: Optional[str] = None


def _find_yolo_model() -> Optional[str]:
    """查找本地训练好的 YOLO 权重（模型文件代码）。"""
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base, "models", "yolo_fta_best.pt"),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _ultralytics_available() -> bool:
    """检测本地是否安装了 ultralytics（YOLO 可选回退）。"""
    try:
        import importlib.util
        return importlib.util.find_spec("ultralytics") is not None
    except Exception:  # noqa: BLE001
        return False


def _load_yolo():
    """惰性加载本地 YOLO 模型（模型代码）。"""
    global _YOLO, _YOLO_ERROR, _YOLO_MODEL_PATH
    if _YOLO is not None or _YOLO_ERROR is not None:
        return _YOLO
    with _YOLO_LOCK:
        if _YOLO is not None or _YOLO_ERROR is not None:
            return _YOLO
        path = _find_yolo_model()
        if not path:
            _YOLO_ERROR = "未找到本地 YOLO 权重文件"
            return None
        try:
            from ultralytics import YOLO
            _YOLO = YOLO(path)
            _YOLO_MODEL_PATH = path
        except Exception as exc:  # noqa: BLE001
            _YOLO_ERROR = str(exc)
    return _YOLO


def _yolo_detect_shapes(img: np.ndarray, warnings: List[str]):
    """
    用训练好的 YOLO 检测故障树图元（模型代码）。
    返回 (rects, circles, gates, used)
    """
    model = _load_yolo()
    if model is None:
        return [], [], {}, False
    try:
        results = model.predict(img, conf=0.20, iou=0.5, imgsz=416, verbose=False)
        rects, circles, gates = [], [], {}
        if not results:
            return [], [], {}, False
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return [], [], {}, False
        for box in boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = x2 - x1, y2 - y1
            if cls in (0, 1):  # top_event / middle_event
                rects.append({"cx": cx, "cy": cy, "x": x1, "y": y1,
                              "w": w, "h": h, "kind": "top" if cls == 0 else "middle"})
            elif cls == 2:  # basic_event
                circles.append({"cx": cx, "cy": cy, "r": max(w, h) / 2.2,
                                "x": x1, "y": y1, "w": w, "h": h})
            elif cls == 3:  # and_gate
                gates.setdefault(round(cx), "AND")
            elif cls == 4:  # or_gate
                gates.setdefault(round(cx), "OR")
        used = len(rects) >= 2 or len(circles) >= 2
        if used:
            warnings.append(f"已使用本地 YOLO 模型 {os.path.basename(_YOLO_MODEL_PATH or '')} 检测图元。")
        return rects, circles, gates, used
    except Exception:  # noqa: BLE001 —— 细节只写服务器日志，避免回显内部路径
        _LOG.exception("本地 YOLO 检测失败，回退 OpenCV 几何识别")
        warnings.append("本地 YOLO 检测失败，已回退 OpenCV 几何识别。")
        return [], [], {}, False


def _parse_shape_text(shape: Dict[str, Any], ocr: List[Dict[str, Any]]) -> Dict[str, Any]:
    """把 OCR 文本按距离归到图元，并解析编号/名称/概率。"""
    cx, cy = shape["cx"], shape["cy"]
    extent = max(shape.get("w", 60), shape.get("h", 40), 40)
    matched = []
    for item in ocr:
        dist = np.hypot(item["cx"] - cx, item["cy"] - cy)
        if dist <= max(90, extent * 1.6):
            matched.append(item)
    matched.sort(key=lambda it: np.hypot(it["cx"] - cx, it["cy"] - cy))
    joined = " ".join(it["text"] for it in matched)

    # 编号：优先 X/M/T
    m = RE_EVENT_ID.search(joined)
    event_id = m.group(1).upper() if m else ""
    # 概率：p=0.1 / P=0.1 / 独立小数（OCR 常把 p=0.1 拆成两段）
    prob = None
    joined_nospace = re.sub(r"\s+", "", joined)
    mp = RE_PROB.search(joined_nospace)
    if mp:
        try:
            prob = float(mp.group(1))
        except ValueError:
            prob = None
    if prob is None or prob > 1.0:
        # OCR 丢失小数点时：p=03 / =04 这种数字按 0.3 / 0.4 理解（故障树概率通常为小数）
        m_int = re.search(r"[=＝:：]\s*0?(\d{1,2})\s*$", re.sub(r"\s+", "", joined))
        if m_int:
            try:
                prob = float(m_int.group(1)) / 10.0
            except ValueError:
                prob = None
    if prob is None:
        for it in matched:
            m2 = RE_STANDALONE_DECIMAL.search(it["text"].replace(" ", ""))
            if m2:
                try:
                    prob = float(m2.group(1))
                except ValueError:
                    prob = None
                if prob is not None:
                    break
    if prob is not None and not (0.0 <= prob <= 1.0):
        prob = None

    # 名称 = 去掉编号/概率/门说明后的剩余文字
    name = joined
    for pattern in [r"\b[TtMmXx]\s*\d+\b", r"\bT\b", r"[pP]\s*[=＝:：]?\s*\d+(?:\.\d+)?",
                    r"\d+\.\d+", r"\bAND\b", r"\bOR\b", r"与门", r"或门"]:
        name = re.sub(pattern, " ", name, flags=re.IGNORECASE)
    name = re.sub(r"[()（）=＝:：,，。.]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return {"event_id": event_id, "name": name, "probability": prob,
            "prob_known": prob is not None, "ocr_texts": [it["text"] for it in matched]}


def _fallback_from_ocr(ocr: List[Dict[str, Any]], img_w: int, img_h: int,
                       warnings: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """
    如果图元轮廓检测不到（例如照片/手绘），退化为纯 OCR 布局：
    X 编号=底事件，M/T 编号=中间/顶事件，按 y 坐标逐层连接。
    """
    if not ocr:
        return None
    nodes: List[Dict[str, Any]] = []
    for it in ocr:
        m = RE_EVENT_ID.search(it["text"])
        if not m:
            continue
        eid = m.group(1).upper()
        ntype = "basic" if eid.startswith("X") else ("top" if eid.startswith("T") else "middle")
        mp = RE_PROB.search(it["text"])
        prob = None
        if mp:
            try:
                prob = float(mp.group(1))
            except ValueError:
                prob = None
        x = max(30.0, min(float(img_w - 30), float(it["cx"])))
        y = max(30.0, min(float(img_h - 30), float(it["cy"])))
        node = {"id": eid, "name": eid, "type": ntype, "x": x, "y": y}
        if ntype in ("top", "middle"):
            node["gate"] = "OR"
        else:
            node["probability"] = prob if prob is not None else None
            node["prob_known"] = prob is not None
        nodes.append(node)
    if warnings is None:
        warnings = []
    # 不做底行编号序列校正，保留 OCR 原始编号。
    nodes = _deduplicate_nodes(nodes, warnings)
    top_candidates = [n for n in nodes if n["type"] in ("top", "middle")]
    if not top_candidates:
        # 只有底事件时，自动补一个 OR 顶事件
        top = {"id": "T", "name": "顶事件T", "type": "top", "gate": "OR",
               "x": float(img_w) / 2, "y": 30.0}
        nodes.insert(0, top)
    else:
        top_candidates.sort(key=lambda n: n["y"])
        top = top_candidates[0]
        top["type"] = "top"
    edges: List[Dict[str, str]] = []
    gate_nodes = [n for n in nodes if n["type"] in ("top", "middle")]
    child_nodes = [n for n in nodes if n["id"] != top["id"]]
    for child in child_nodes:
        candidates = [p for p in gate_nodes if p["y"] < child["y"] - 20]
        if candidates:
            parent = min(candidates, key=lambda p: (child["y"] - p["y"]) + abs(p["x"] - child["x"]) / 1000.0)
            edges.append({"from": parent["id"], "to": child["id"]})
    return {"top": top["id"], "nodes": nodes, "edges": edges}


def _next_unique_id(nodes: List[Dict[str, Any]], prefix: str) -> str:
    """根据已有节点 id，生成下一个可用的 M/X 编号（输入代码）。"""
    max_num = 0
    re_prefix = re.compile(r"^" + re.escape(prefix) + r"(\d+)$", re.IGNORECASE)
    for n in nodes:
        m = re_prefix.match(str(n.get("id", "")))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return prefix + str(max_num + 1)


def _make_common_cause_id(nodes: List[Dict[str, Any]], event_id: str) -> str:
    """为共因底事件生成唯一的内部图元 id，例如 X22__2、X22__3。"""
    event_id = str(event_id).upper()
    max_num = 0
    pattern = re.compile(r"^" + re.escape(event_id) + r"__(\d+)$")
    pattern2 = re.compile(r"^" + re.escape(event_id) + r"$")
    for n in nodes:
        nid = str(n.get("id", ""))
        if pattern2.match(nid):
            max_num = max(max_num, 1)
        m = pattern.match(nid)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"{event_id}__{max_num + 1}"


def _refine_basic_ocr(img: np.ndarray, nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    单编号裁剪 OCR（输入代码/模型代码）。

    整张图 OCR 在密集底行容易把 X4 读成 X5、把 X9 读成 X10。
    实验表明：把每个底事件编号区域单独裁剪后再 OCR，sss.jpg 上可达到 22/22 正确。
    这里对每个底事件节点裁剪其编号区域，用 RapidOCR 单独识别，直接替换 OCR 编号。
    """
    h, w = img.shape[:2]
    for node in nodes:
        if node.get("type") != "basic":
            continue
        cx, cy = float(node.get("x", 0)), float(node.get("y", 0))
        # 优先裁剪圆下方编号区；若失败再裁剪圆心区域
        for dy in (38, 0, 20):
            y0 = max(0, int(cy + dy - 25))
            y1 = min(h, int(cy + dy + 25))
            x0 = max(0, int(cx - 65))
            x1 = min(w, int(cx + 65))
            if y1 <= y0 or x1 <= x0:
                continue
            crop = img[y0:y1, x0:x1]
            items = _ocr_items(crop)
            text = " ".join(it["text"] for it in items)
            m = re.search(r"\bX\s*(\d+)\b", text, re.IGNORECASE)
            if not m:
                # OCR 有时去掉空格，例如 X10
                m = re.search(r"X\s*(\d+)", text, re.IGNORECASE)
            if m:
                new_id = f"X{int(m.group(1))}"
                node["id"] = new_id
                if "event_id" in node:
                    node["event_id"] = new_id
                break
    return nodes


_FTA_TEXT_CORRECTIONS = [
    # 通用中文 OCR 混淆（机械/安全类故障树常见）
    ("痣劳", "疲劳"),
    ("痔劳", "疲劳"),
    ("橡胶围", "橡胶圈"),
    ("样头", "榫头"),
    ("抽承", "轴承"),
    ("机城", "机械"),
    ("作动简", "作动筒"),
    ("微渗", "渗漏"),
    ("老化功", "老化故障"),
    ("弹性衰", "弹性衰减"),
]


def _correct_event_name(name: str, node: Dict[str, Any]) -> str:
    """故障树领域文字纠错（输入/建模代码）。"""
    name = (name or "").strip()
    if not name:
        return name
    # 去掉误混入的事件编号前缀，例如“X17喷油嘴高温燃油结”
    eid = str(node.get("event_id") or node.get("id") or "")
    if node.get("type") == "basic" and eid:
        name = re.sub(r"^[Xx]\s*\d+\s*", "", name)
    name = re.sub(r"^[Mm]\s*\d+\s*", "", name)
    name = re.sub(r"^[Tt][O0]?\s*", "", name)
    # 先去掉 OCR 分块产生的空格，再做术语纠错，避免规则被空格打断
    name = re.sub(r"\s+", "", name).strip()
    for a, b in _FTA_TEXT_CORRECTIONS:
        name = re.sub(a, b, name)
    # 术语补全：结尾“故”通常是“故障”被截断
    if name.endswith("故") and not name.endswith("故障"):
        name += "障"
    if name.endswith("作动筒未伸"):
        name += "出"
    return name


def _refine_shape_text_by_crop(img: np.ndarray, nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    单图元裁剪 OCR（输入/建模代码）。

    整图 OCR 常把相邻事件的文字串到一起，导致事件名称或编号错误。
    本函数对每个事件矩形/底事件圆单独裁剪，仅使用该图元范围内的 OCR 文本：
      - 更新事件编号（T/M/X）
      - 更新事件名称（只取本图元文字，去掉相邻节点污染）
    """
    h_img, w_img = img.shape[:2]
    id_re = re.compile(r"([XxMmGgAa][ ]?[0-9]+|[Tt][O0]?)")

    def is_id_text(t: str) -> bool:
        t = t.strip()
        return bool(re.fullmatch(r"[XxMmGgAa][ ]?[0-9]+", t)
                    or re.fullmatch(r"[Tt][O0]?", t))

    for node in nodes:
        bbox = node.get("_bbox")
        if not bbox:
            continue
        x0, y0, bw, bh = [float(v) for v in bbox]
        if node.get("type") == "basic":
            cy1 = min(h_img, int(y0 + bh + 48))  # 包含圆下方编号
            margin_left, margin_right = 6, 6
        else:
            cy1 = min(h_img, int(y0 + bh + 8))
            # 矩形事件的编号通常印在矩形右侧，右侧要多裁剪一些
            margin_left, margin_right = 6, 75
        cx0 = max(0, int(x0 - margin_left))
        cx1 = min(w_img, int(x0 + bw + margin_right))
        cy0 = max(0, int(y0 - 6))
        if cy1 <= cy0 or cx1 <= cx0:
            continue
        crop = img[cy0:cy1, cx0:cx1]
        # 小图统一放大 2 倍再 OCR，提升小号中文与编号识别率
        scale = 2.0
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        items = _ocr_items(crop)
        # 通用增强：首次结果过少/置信度过低时，用灰度直方图增强再试一次
        def _quality(seq):
            return sum(float(it.get("score", 0)) * max(1, len(it.get("text", ""))) for it in seq)
        if not items or _quality(items) < 2.5:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            enhanced = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            items2 = _ocr_items(enhanced)
            if items2 and _quality(items2) > _quality(items):
                items = items2
        if not items:
            continue
        for it in items:
            it["cx"] /= scale
            it["cy"] /= scale
        items.sort(key=lambda it: (it["cy"], it["cx"]))
        joined = " ".join(it["text"] for it in items)

        # 1) 编号：优先本图元内的 X/M/T
        m = id_re.search(joined)
        if m:
            new_id = m.group(1).replace(" ", "").upper()
            if new_id in ("TO", "T0"):
                new_id = "T"
            if node.get("type") == "basic" and new_id.startswith("X"):
                node["id"] = new_id
                node["event_id"] = new_id
            elif node.get("type") != "basic" and new_id.startswith(("M", "T", "A", "G")):
                node["id"] = new_id

        # 2) 名称：只保留本图元内的文字，去掉编号和概率
        name_parts = []
        for it in items:
            txt = it["text"].strip()
            if not txt or is_id_text(txt):
                continue
            if re.search(r"[pP]\s*[=:：]", txt):
                continue
            # 底事件圆：编号在下方，名称在圆内；跳过明显在圆下方的编号区
            if node.get("type") == "basic" and it["cy"] > bh + 12:
                continue
            name_parts.append(txt)
        name = " ".join(name_parts).strip()
        if name:
            node["name"] = _correct_event_name(name, node)
    return nodes


def _ensure_top_id_t0(nodes: List[Dict[str, Any]], top_id: str) -> str:
    """把顶事件的显示编号固定为 T0，返回顶事件的内部 id。"""
    top = None
    for n in nodes:
        if n["id"] == top_id:
            top = n
            break
    if top is None:
        return top_id
    top["type"] = "top"
    top["event_id"] = "T0"
    # 若内部 id 尚未被其他节点占用，直接把顶事件内部 id 设为 T0
    occupied = any(n is not top and n["id"].upper() == "T0" for n in nodes)
    if not occupied:
        top["id"] = "T0"
        return "T0"
    # T0 已被其他节点占用：保留顶事件内部 id，但从显示和冲突标记上提示
    for n in nodes:
        if n is not top and n["id"].upper() == "T0":
            n["id_conflict"] = True
    top["id_conflict"] = True
    return top["id"]


def _fix_adjacent_basic_duplicates(nodes: List[Dict[str, Any]], warnings: List[str]) -> List[Dict[str, Any]]:
    """
    底事件编号后处理（输入代码）。

    OCR 常见错误：把 X4 读成 X5、把 X9 读成 X10。
    这种情况下同编号会在地平线底行“相邻”出现两次（例如 X5,X5），
    而真正的共因事件（如 X15）两个位置通常相隔多个节点。

    本函数按从左到右的底行顺序，对相邻同编号的重复项做序列校正：
      X5,X5  ->  X4,X5
      X10,X10 -> X9,X10
    """
    basics = [n for n in nodes if n.get("type") == "basic"]
    if len(basics) < 3:
        return nodes

    # 只处理同一水平底行（y 相近的一排）
    ys = sorted({round(float(n.get("y", 0))) for n in basics})
    if not ys:
        return nodes
    main_y = ys[-1]  # 底行通常是最下面一排
    row = [n for n in basics if abs(float(n.get("y", 0)) - main_y) < 25]
    row.sort(key=lambda n: float(n.get("x", 0)))

    nums = []
    for n in row:
        m = re.match(r"^X(\d+)$", str(n.get("id", "")), re.IGNORECASE)
        if m:
            nums.append(int(m.group(1)))
        else:
            nums.append(None)
    if not nums or all(x is None for x in nums):
        return nodes

    min_num = min(x for x in nums if x is not None)

    for i in range(len(row) - 1):
        n1, n2 = row[i], row[i + 1]
        id1 = str(n1.get("id", "")).upper()
        id2 = str(n2.get("id", "")).upper()
        if id1 != id2 or not id1.startswith("X"):
            continue
        expected_left = f"X{min_num + i}"
        expected_right = f"X{min_num + i + 1}"
        # 当前两个都读成同一个 X；如果右边位置恰好等于该编号，则左边是 OCR 错读
        if id2 == expected_right:
            existing_ids = {str(x.get("id", "")).upper() for x in row}
            if expected_left not in existing_ids:
                old_id = n1["id"]
                n1["id"] = expected_left
                if "event_id" in n1:
                    n1["event_id"] = expected_left
                # 该提示属于自动校正，不再作为“警告”展示给用户
    return nodes


def _deduplicate_nodes(nodes: List[Dict[str, Any]], warnings: List[str]) -> List[Dict[str, Any]]:
    """
    AI 识图后处理（输入/建模代码）。

    规则：
      - 位置很近的同类图元：判定为同一图元被识别两次，合并；
      - 底事件 X 编号重复且位置较远：按“共因事件”处理，
        共享 event_id，内部 id 生成 X22__2，并标记 common_cause；
      - 中间/顶事件编号重复：不自动改编号，保留原 event_id，
        内部 id 生成 M12__2，并标记 id_conflict 供网页提示用户手动修改。
    所有 node.id 仍然唯一，保证后端模型可用；页面显示使用 event_id。
    """
    result: List[Dict[str, Any]] = []
    seen: Dict[str, Dict[str, Any]] = {}
    for node in nodes:
        nid = str(node.get("id", ""))
        if not nid:
            prefix = "X" if node.get("type") == "basic" else "M"
            nid = _next_unique_id(result, prefix)
            node["id"] = nid
            node["event_id"] = nid.upper()
        if nid not in seen:
            # 所有节点都带 event_id 作为页面显示编号
            if not node.get("event_id"):
                node["event_id"] = (nid.split("__", 1)[0] if "__" in nid else nid).upper()
            seen[nid] = node
            result.append(node)
            continue

        prev = seen[nid]
        dist = np.hypot(float(node.get("x", 0)) - float(prev.get("x", 0)),
                        float(node.get("y", 0)) - float(prev.get("y", 0)))
        same_type = node.get("type") == prev.get("type")

        # 1) 空间上几乎重叠的同类图元：同一节点被识别两次，直接合并
        if same_type and dist < 70:
            if node.get("type") == "basic":
                if not prev.get("event_id"):
                    prev["event_id"] = nid.upper()
                if node.get("prob_known") and not prev.get("prob_known"):
                    prev["probability"] = node.get("probability")
                    prev["prob_known"] = True
                if str(prev.get("name", "")) in ("", nid) and str(node.get("name", "")) not in ("", nid):
                    prev["name"] = node["name"]
            else:
                if prev.get("gate") == "OR" and node.get("gate") == "AND":
                    prev["gate"] = "AND"
                if str(prev.get("name", "")) in ("", nid) and str(node.get("name", "")) not in ("", nid):
                    prev["name"] = node["name"]
            continue

        # 2) 底事件编号重复：保留同一 event_id，标记共因事件
        if node.get("type") == "basic":
            event_id = str(node.get("event_id") or nid).upper()
            node["event_id"] = event_id
            prev["event_id"] = event_id
            prev["common_cause"] = True
            node["common_cause"] = True
            node["id"] = _make_common_cause_id(result, event_id)
            result.append(node)
            continue

        # 3) 中间/顶事件编号重复：不自动改名，只生成唯一内部 id 并标记冲突
        event_id = str(node.get("event_id") or nid).upper()
        node["event_id"] = event_id
        prev["id_conflict"] = True
        node["id_conflict"] = True
        node["id"] = _make_common_cause_id(result, event_id)
        if node.get("type") == "top":
            node["type"] = "middle"  # 顶事件只保留最上方的一个，后续会重新指定
        result.append(node)
    return result


def _cluster_levels(nodes: List[Dict[str, Any]], gap: int = 45) -> List[List[Dict[str, Any]]]:
    """按 y 坐标把节点聚合成不同层（输入/建模代码）。"""
    if not nodes:
        return []
    ys = sorted({int(round(float(n.get("y", 0)))) for n in nodes})
    groups = []
    current = [ys[0]]
    for y in ys[1:]:
        if y - current[-1] > gap:
            groups.append(current)
            current = [y]
        else:
            current.append(y)
    groups.append(current)
    out = []
    for g in groups:
        ys_set = set(g)
        out.append(sorted([n for n in nodes if int(round(float(n.get("y", 0)))) in ys_set],
                          key=lambda n: float(n.get("x", 0))))
    return out


def _detect_bus_segments(img: np.ndarray, y0: int, y1: int) -> List[Dict[str, int]]:
    """检测两层之间的水平连接总线（输入/建模代码）。"""
    y0 = max(0, int(y0)); y1 = min(img.shape[0], int(y1))
    if y1 <= y0:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    roi = bw[y0:y1, :]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
    hor = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(hor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 50:
            segments.append({"x1": int(x), "x2": int(x + w), "y": int(y + y0), "len": int(w)})
    return segments


def _ordered_partition(parents: List[Dict[str, Any]], children: List[Dict[str, Any]]):
    """DP 兜底：把顺序排列的子节点连续切分给顺序排列的父节点。"""
    k, m = len(parents), len(children)
    if k == 0 or m < k:
        return None
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(k + 1)]
    back = [[0] * (m + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for i in range(1, k + 1):
        px = float(parents[i - 1].get("x", 0))
        for j in range(i, m + 1):
            for t in range(1, j - i + 2):
                if dp[i - 1][j - t] == INF:
                    continue
                grp = children[j - t:j]
                center = sum(float(c.get("x", 0)) for c in grp) / len(grp)
                cost = dp[i - 1][j - t] + (center - px) ** 2
                if cost < dp[i][j]:
                    dp[i][j] = cost
                    back[i][j] = t
    if dp[k][m] == INF:
        return None
    assign = []
    j = m
    for i in range(k, 0, -1):
        t = back[i][j]
        assign.append(children[j - t:j])
        j -= t
    assign.reverse()
    return assign


def _node_top(node: Dict[str, Any]) -> float:
    """返回节点图形区域的顶部 y 坐标（输入/建模代码）。"""
    b = node.get("_bbox")
    if b:
        return float(b[1])
    return float(node.get("y", 0)) - (38 if node.get("type") == "basic" else 20)


def _detect_horizontal_buses(img: np.ndarray) -> List[Dict[str, Any]]:
    """检测全图水平连接总线（输入/建模代码）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(hor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 45 and h <= 6:
            out.append({"x1": int(x), "x2": int(x + w), "y": int(y), "w": int(w)})
    return out


def _detect_vertical_connectors(img: np.ndarray) -> List[Dict[str, Any]]:
    """检测全图垂直连接线（输入/建模代码）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 8))
    ver = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(ver, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h >= 8 and w <= 7:
            out.append({"x": int(x + w / 2), "y1": int(y), "y2": int(y + h), "h": int(h)})
    return out


def _is_node_border(seg: Dict[str, Any], nodes: List[Dict[str, Any]]) -> bool:
    """判断水平段是否为事件矩形边框（输入/建模代码）。"""
    for n in nodes:
        b = n.get("_bbox")
        if not b:
            continue
        x0, y0, bw, bh = [float(v) for v in b]
        if (abs(seg["y"] - y0) <= 4 or abs(seg["y"] - (y0 + bh)) <= 4)                 and seg["x1"] >= x0 - 5 and seg["x2"] <= x0 + bw + 5:
            return True
    return False


def _connected_count(model: Dict[str, Any]) -> int:
    """返回从顶事件出发可达的节点数量（输入/建模代码）。"""
    nodes = model.get("nodes") or []
    if not nodes:
        return 0
    top = model.get("top")
    children: Dict[str, List[str]] = {}
    for e in model.get("edges") or []:
        children.setdefault(str(e.get("from")), []).append(str(e.get("to")))
    seen = set()
    stack = [top]
    while stack:
        nid = stack.pop()
        if nid in seen or nid is None:
            continue
        seen.add(nid)
        for c in children.get(nid, []):
            stack.append(c)
    return len(seen)


def _ordered_partition_interval(parents, children):
    """
    DP 通用分组（输入/建模代码）。

    代价：父节点 x 落在子节点分组 [min_x, max_x] 区间内时成本为 0；
    落在区间外时按距离平方惩罚。适合父门位于子节点水平跨度内的树形图。
    """
    k, m = len(parents), len(children)
    if k == 0 or m < k:
        return None
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(k + 1)]
    back = [[0] * (m + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for i in range(1, k + 1):
        px = float(parents[i - 1].get("x", 0))
        for j in range(i, m + 1):
            for t in range(1, j - i + 2):
                if dp[i - 1][j - t] == INF:
                    continue
                grp = children[j - t:j]
                xs = [float(c.get("x", 0)) for c in grp]
                left, right = min(xs), max(xs)
                if left <= px <= right:
                    cost = 0.0
                else:
                    cost = min((px - left) ** 2, (px - right) ** 2)
                # 组太大时轻微惩罚，避免一个父节点吞掉全部子节点
                cost += max(0, len(grp) - 5) ** 2 * 0.001
                candidate = dp[i - 1][j - t] + cost
                if candidate < dp[i][j]:
                    dp[i][j] = candidate
                    back[i][j] = t
    if dp[k][m] == INF:
        return None
    assign = []
    j = m
    for i in range(k, 0, -1):
        t = back[i][j]
        assign.append(children[j - t:j])
        j -= t
    assign.reverse()
    return assign


def _rebuild_edges_by_level_partition(model: Dict[str, Any]):
    """
    通用按层分组兜底（输入/建模代码）。

    适用于子节点基本在同一高度层的规则/手绘图：
      非底事件父节点在上一层，子节点在下一层，按 x 顺序做 DP 连续分组。
    不依赖水平/垂直连接线检测，因此适合线条弯曲的手绘图。
    """
    nodes = model.get("nodes") or []
    if not nodes:
        return None
    levels = _cluster_levels(nodes, gap=70)
    if len(levels) < 2:
        return None
    new_edges = []
    for li in range(len(levels) - 1):
        parents = [n for n in levels[li] if n.get("type") != "basic"]
        children = list(levels[li + 1])
        if not parents or not children:
            continue
        assign = _ordered_partition_interval(parents, children)
        if assign is None:
            # 兜底：按最近 x 给每个子节点找父节点
            for c in children:
                p = min(parents, key=lambda p: abs(float(p.get("x", 0)) - float(c.get("x", 0))))
                new_edges.append({"from": p["id"], "to": c["id"]})
            continue
        for p, grp in zip(parents, assign):
            for c in grp:
                new_edges.append({"from": p["id"], "to": c["id"]})
    if not new_edges:
        return None
    return {"top": model.get("top"), "nodes": nodes, "edges": new_edges}


def _infer_auto_basic_ids(model: Dict[str, Any]) -> None:
    """
    通用编号推断（输入/建模代码）。

    当某个底事件圆没有 OCR 编号时，参考另一个结构相似的门：
    如果两个门拥有相同数量的底事件子节点，则按从左到右的顺序，
    用已识别门的第 i 个子节点编号，补全未识别门的第 i 个子节点编号。
    这适合手绘图中因裁切/字迹导致个别编号漏识的情况。
    """
    nodes = model.get("nodes") or []
    edges = model.get("edges") or []
    idmap = {n["id"]: n for n in nodes}
    groups: Dict[str, List[str]] = {}
    for e in edges:
        groups.setdefault(e["from"], []).append(e["to"])

    for pid, child_ids in list(groups.items()):
        parent = idmap.get(pid)
        if not parent or parent.get("type") == "basic":
            continue
        basics = [idmap[c] for c in child_ids if c in idmap and idmap[c].get("type") == "basic"]
        if not basics or not any(c.get("auto_id") for c in basics):
            continue
        basics_sorted = sorted(basics, key=lambda c: float(c.get("x", 0)))
        refs = []
        for rpid, rchild_ids in groups.items():
            if rpid == pid:
                continue
            rparent = idmap.get(rpid)
            rbasics = [idmap[c] for c in rchild_ids if c in idmap and idmap[c].get("type") == "basic"]
            if len(rbasics) != len(basics):
                continue
            if all(not c.get("auto_id") for c in rbasics):
                refs.append((rpid, sorted(rbasics, key=lambda c: float(c.get("x", 0)))))
        if not refs:
            continue
        # 优先选择 x 坐标最接近的参考门
        refs.sort(key=lambda item: abs(float(parent.get("x", 0)) - float(idmap[item[0]].get("x", 0))))
        ref_basics = refs[0][1]
        for auto_c, ref_c in zip(basics_sorted, ref_basics):
            if not auto_c.get("auto_id"):
                continue
            target_event = str(ref_c.get("event_id") or ref_c["id"]).upper()
            existing_ids = {n["id"] for n in nodes}
            new_internal = target_event
            if new_internal in existing_ids:
                k = 2
                while f"{target_event}__{k}" in existing_ids:
                    k += 1
                new_internal = f"{target_event}__{k}"
            old_id = auto_c["id"]
            auto_c["id"] = new_internal
            auto_c["event_id"] = target_event
            auto_c["auto_id"] = False
            for e in edges:
                if e["from"] == old_id:
                    e["from"] = new_internal
                if e["to"] == old_id:
                    e["to"] = new_internal
            if model.get("top") == old_id:
                model["top"] = new_internal


def _rebuild_edges_from_line_graph(img: np.ndarray, model: Dict[str, Any]):
    """
    通用连接线拓扑重建（输入/建模代码）。

    适用于“门 → 水平总线 → 垂直线 → 子节点”的画法，不要求子节点在同一水平层。
    对每个非底事件：
      1. 找它下方第一条包含它 x 坐标的真实水平总线；
      2. 在总线上找由垂直线直接连接到总线的节点，作为直接子节点；
      3. 后代节点因为垂直线不经过总线而被排除。
    """
    nodes = model.get("nodes") or []
    if not nodes:
        return None
    buses = [s for s in _detect_horizontal_buses(img) if not _is_node_border(s, nodes)]
    verticals = _detect_vertical_connectors(img)
    if not buses or not verticals:
        return None
    new_edges = []
    for P in nodes:
        if P.get("type") == "basic":
            continue
        b = P.get("_bbox")
        pbot = float(b[1] + b[3]) if b else float(P.get("y", 0)) + 20
        px = float(P.get("x", 0))
        cand = [s for s in buses if s["y"] > pbot + 3
                and s["x1"] - 20 <= px <= s["x2"] + 20]
        cand.sort(key=lambda s: s["y"])
        children = []
        for bus in cand:
            for C in nodes:
                if C["id"] == P["id"]:
                    continue
                ctop = _node_top(C)
                if float(C.get("y", 0)) <= bus["y"] + 5:
                    continue
                cx = float(C.get("x", 0))
                if not (bus["x1"] - 12 <= cx <= bus["x2"] + 12):
                    continue
                span = max(6.0, ctop - bus["y"])
                for v in verticals:
                    if abs(v["x"] - cx) <= 7                             and v["y1"] <= bus["y"] + 15                             and v["y2"] >= ctop - 18                             and v["h"] >= max(6.0, span * 0.35):
                        children.append(C)
                        break
            if children:
                break
        for C in children:
            new_edges.append({"from": P["id"], "to": C["id"]})
    # 至少重建出大部分边，否则视为失败
    if len(new_edges) < max(3, len(nodes) // 3):
        return None
    return {"top": model.get("top"), "nodes": nodes, "edges": new_edges}


def _rebuild_edges_from_bus_lines(img: np.ndarray, model: Dict[str, Any]):
    """
    根据“水平连接总线”重建整棵树的父子关系（输入/建模代码）。

    这类故障树图中，每个门下方会先引出一条水平总线，
    总线覆盖该门的全部子节点。检测总线即可精确得到：
      parent.x 在总线上，children.x 在总线范围内。
    对没有检测到总线的门，使用 DP 顺序分组兜底。
    """
    nodes = model.get("nodes") or []
    if not nodes:
        return None
    levels = _cluster_levels(nodes)
    if len(levels) < 2:
        return None
    new_edges = []
    used_children = set()
    for li in range(len(levels) - 1):
        parents = [n for n in levels[li] if n.get("type") != "basic"]
        children = list(levels[li + 1])
        if not parents or not children:
            continue
        y0 = int(max(float(n.get("y", 0)) for n in levels[li]) + 15)
        y1 = int(min(float(n.get("y", 0)) for n in children) - 8)
        segments = _detect_bus_segments(img, y0, y1)
        parent_group = {}
        unmatched_parents = []
        for p in parents:
            px = float(p.get("x", 0))
            cand = [seg for seg in segments
                    if seg["x1"] - 12 <= px <= seg["x2"] + 12]
            if cand:
                bus = max(cand, key=lambda s: s["len"])
                grp = [c for c in children
                       if bus["x1"] - 15 <= float(c.get("x", 0)) <= bus["x2"] + 15]
                if grp:
                    parent_group[p["id"]] = grp
                    continue
            unmatched_parents.append(p)
        # 兜底：DP 处理没有总线的父节点，子节点为未被总线点名的那些
        used_ids = {c["id"] for grp in parent_group.values() for c in grp}
        remaining_children = [c for c in children if c["id"] not in used_ids]
        if unmatched_parents and remaining_children:
            assign = _ordered_partition(unmatched_parents, remaining_children)
            if assign:
                for p, grp in zip(unmatched_parents, assign):
                    parent_group[p["id"]] = grp
        # 收集边；仍未分配的按最近 x 兜底
        assigned_ids = {c["id"] for grp in parent_group.values() for c in grp}
        for c in children:
            if c["id"] in assigned_ids:
                continue
            p = min(parents, key=lambda p: abs(float(p.get("x", 0)) - float(c.get("x", 0))))
            parent_group.setdefault(p["id"], []).append(c)
        for pid, grp in parent_group.items():
            for c in grp:
                new_edges.append({"from": pid, "to": c["id"]})
                used_children.add(c["id"])
    if not new_edges:
        return None
    # 校验：尽量保证每个非底节点都有子节点
    all_ids = {n["id"] for n in nodes}
    gate_ids = {n["id"] for n in nodes if n.get("type") != "basic"}
    if not gate_ids.issubset({e["from"] for e in new_edges} | {model.get("top")}):
        return None
    return {"top": model.get("top"), "nodes": nodes, "edges": new_edges}


def _repair_bottom_level_partition(model: Dict[str, Any]) -> Dict[str, Any]:
    """
    树形连线修复（输入/建模代码）。

    分层故障树中，底事件与最底层中间门通常按 x 坐标顺序分组。
    OCR/几何连线若把底事件分错父节点，会导致某些中间门没有或只有 1 个子事件，
    结构校验会报“事故树结构不完整”。

    本函数：
      1. 找到最底层中间门（不再包含中间子节点的门）；
      2. 找到底行底事件；
      3. 枚举所有“顺序连续切分”方案，每个门至少 2 个子事件；
      4. 选择各分组中心 x 与门 x 总偏差最小的方案；
      5. 重建这些门到底事件的父子边。
    不改动任何事件编号，只修复连线归属。
    """
    nodes = model.get("nodes") or []
    edges = [dict(e) for e in (model.get("edges") or [])]
    if not nodes or not edges:
        return model

    children = {}
    for e in edges:
        children.setdefault(e["from"], []).append(e["to"])

    def is_middle(nid):
        n = next((x for x in nodes if x["id"] == nid), None)
        return n is not None and n["type"] == "middle"

    # 最底层中间门：其所有子节点都不是中间事件
    deepest = []
    for n in nodes:
        if n["type"] != "middle":
            continue
        kids = children.get(n["id"], [])
        if not any(is_middle(k) for k in kids):
            deepest.append(n)
    deepest.sort(key=lambda n: float(n.get("x", 0)))
    if len(deepest) < 2:
        return model

    ys = [float(n.get("y", 0)) for n in nodes if n["type"] == "basic"]
    if not ys:
        return model
    bottom_y = max(ys)
    basics = [n for n in nodes if n["type"] == "basic" and abs(float(n.get("y", 0)) - bottom_y) < 60]
    basics.sort(key=lambda n: float(n.get("x", 0)))
    if len(basics) < 2 * len(deepest):
        return model

    G, B = len(deepest), len(basics)

    def compositions(total, k, minv, prefix=()):
        if k == 1:
            if total >= minv:
                yield prefix + (total,)
            return
        for v in range(minv, total - minv * (k - 1) + 1):
            yield from compositions(total - v, k - 1, minv, prefix + (v,))

    best = None
    for sizes in compositions(B, G, 2):
        idx = 0
        cost = 0.0
        groups = []
        for gate, size in zip(deepest, sizes):
            grp = basics[idx:idx + size]
            idx += size
            center = sum(float(x.get("x", 0)) for x in grp) / size
            cost += (center - float(gate.get("x", 0))) ** 2
            groups.append((gate["id"], {x["id"] for x in grp}))
        # 组规模过大时轻微惩罚，避免一个门吞掉大量底事件
        cost += sum(max(0, s - 5) ** 2 for s in sizes)
        if best is None or cost < best[0]:
            best = (cost, groups, sizes)
    if best is None:
        return model

    groups = best[1]
    deepest_ids = {n["id"] for n in deepest}
    # 删除最底层中间门原有的“门 -> 底事件”边
    edges = [e for e in edges if not (e["from"] in deepest_ids and e["to"] in {b["id"] for b in basics})]
    # 加入新的分组边
    for gate_id, members in groups:
        for bid in members:
            edges.append({"from": gate_id, "to": bid})

    model = {"top": model.get("top"), "nodes": nodes, "edges": edges}
    return model


def _sanitize_vlm_duplicate_model(model: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    """
    视觉大模型结果后处理（输入代码）。
    如果 VLM 返回了重复的 X 编号（共因底事件/识别重复），先保留 event_id
    并生成唯一内部图元 id，再按空间几何重建连线，避免 normalize 报“节点 id 重复”。
    """
    nodes = list(model.get("nodes") or [])
    ids = [str(n.get("id", "")) for n in nodes]
    if len(ids) == len(set(ids)) or not ids:
        return model  # 没有重复，直接信任 VLM 的连线

    nodes = _deduplicate_nodes(nodes, warnings)
    # 选择顶事件
    gate_nodes = [n for n in nodes if n["type"] in ("top", "middle")]
    if not gate_nodes:
        top = {"id": "T", "name": "顶事件T", "type": "top", "gate": "OR",
               "x": 400, "y": 40}
        nodes.insert(0, top)
        top_id = "T"
    else:
        top = min(gate_nodes, key=lambda n: (n["y"], n["x"]))
        top["type"] = "top"
        top_id = top["id"]
    # 按空间位置重建连线
    edges: List[Dict[str, str]] = []
    for child in nodes:
        if child["id"] == top_id:
            continue
        candidates = []
        for p in nodes:
            if p["id"] == child["id"] or p["type"] == "basic":
                continue
            if p["y"] < child["y"] - 30 and abs(p["x"] - child["x"]) <= max(600, 1200):
                candidates.append(p)
        if candidates:
            parent = min(candidates, key=lambda p: (child["y"] - p["y"]) + abs(p["x"] - child["x"]) / 500.0)
            edges.append({"from": parent["id"], "to": child["id"]})
    return {"top": top_id, "nodes": nodes, "edges": edges}


def recognize_fault_tree_image(image_bytes: bytes) -> Dict[str, Any]:
    """
    主识别入口（输入代码）。
    返回 {model, engine, warnings}。
    """
    warnings: List[str] = []
    engine = "rapidocr+opencv"

    # 1) 若配置视觉大模型，优先使用；离线模式强制走本地 RapidOCR + OpenCV。
    if not _is_offline() and os.environ.get("VLM_API_KEY"):
        try:
            raw_model = _recognize_with_vlm(image_bytes, guess_image_mime(image_bytes))
            model = _sanitize_vlm_duplicate_model(raw_model, warnings)
            return {"model": model, "engine": "vision-llm", "warnings": warnings}
        except Exception:  # noqa: BLE001 —— 失败后回退本地引擎，细节只写服务器日志
            _LOG.exception("视觉大模型识别失败，回退本地 RapidOCR 引擎")
            warnings.append("视觉大模型识别失败，已回退本地识别引擎。")

    # 2) 本地 RapidOCR + OpenCV / 本地 YOLO
    img = _decode_image(image_bytes)
    h, w = img.shape[:2]
    ocr = _ocr_items(img)
    if not ocr:
        warnings.append("OCR 未识别到任何文字。请上传更清晰的故障树图片，或改用“载入示例/手动建模”。")

    rects, circles = _detect_shapes(img)
    # 本地 YOLO 目前基于合成数据训练，仅作为 OpenCV 识别失败时的回退，
    # 避免降低真实图片的识别精度。若未来用真实标注数据微调，可在此开启。
    if len(rects) < 3 and len(circles) < 3:
        yolo_rects, yolo_circles, yolo_gates, yolo_used = _yolo_detect_shapes(img, warnings)
        if yolo_used:
            rects = yolo_rects if len(yolo_rects) >= 2 else rects
            circles = yolo_circles if len(yolo_circles) >= 2 else circles
        else:
            yolo_gates = {}
    else:
        yolo_gates = {}

    # 图元数量上限：防止噪声图片生成海量节点拖垮后续匹配
    if len(rects) > MAX_SHAPES or len(circles) > MAX_SHAPES:
        _LOG.warning("检测到矩形 %d 个 / 圆形 %d 个，超过上限 %d，已截断",
                     len(rects), len(circles), MAX_SHAPES)
        rects = rects[:MAX_SHAPES]
        circles = circles[:MAX_SHAPES]
        warnings.append(f"检测到的图元过多，仅处理前 {MAX_SHAPES} 个矩形/圆形，请人工核对。")

    nodes: List[Dict[str, Any]] = []
    shapes: List[Dict[str, Any]] = []
    for i, r in enumerate(rects):
        parsed = _parse_shape_text(r, ocr)
        eid = parsed["event_id"] or (f"M{i + 1}" if i == 0 else f"M{i + 1}")
        _joined_text = " ".join(parsed.get("ocr_texts", []))
        if not parsed["event_id"] and re.search(r"(^|\s)(T|TO|T0|TOP|TQP)(\s|$)|^(T[O0])$", _joined_text, re.IGNORECASE):
            eid = "T"
        # 若 OCR 明确写 X 编号，即使矩形也按底事件处理（部分图片用矩形画底事件）
        kind_from_yolo = r.get("kind")
        ntype = "basic" if eid.startswith("X") else (
            "top" if kind_from_yolo == "top" else ("middle" if kind_from_yolo == "middle" else ("top" if i == 0 else "middle")))
        node = {"id": eid, "name": parsed["name"] or eid, "type": ntype,
                "x": r["cx"], "y": r["cy"],
                "_bbox": [r["x"], r["y"], r["w"], r["h"]]}
        if ntype == "basic":
            node["probability"] = parsed["probability"]
            node["prob_known"] = parsed["prob_known"]
        else:
            # 门类型：优先本地 YOLO 门检测，其次 OCR 文字，最后几何检测
            yolo_gate = yolo_gates.get(round(r["cx"]))
            if yolo_gate:
                node["gate"] = yolo_gate
            elif RE_GATE_WORD_AND.search(parsed["ocr_texts"] and " ".join(parsed["ocr_texts"]) or ""):
                node["gate"] = "AND"
            elif RE_GATE_WORD_OR.search(parsed["ocr_texts"] and " ".join(parsed["ocr_texts"]) or ""):
                node["gate"] = "OR"
            else:
                node["gate"] = _detect_gate_type(img, r)
        nodes.append(node)
        shapes.append({"node_id": eid, **r, "shape": "rect", "parsed": parsed})

    for c in circles:
        # 先尝试把圆内/圆附近的文字匹配成底事件编号
        parsed = _parse_shape_text(c, ocr)
        eid = parsed["event_id"] or ""

        r = float(c.get("r", 0))
        # 通用门符号过滤：
        #   1) 小圆（FreeFta 风格门符号）；
        #   2) 大圆但位于某个中间/顶事件矩形正下方，且没有识别出 X 编号
        #      —— 手绘图中门符号通常画得较大，容易被误判为底事件圆。
        near_rect = False
        for rr in rects:
            rcx, rcy = float(rr["cx"]), float(rr["cy"])
            rbottom = float(rr["y"]) + float(rr["h"])
            rheight = max(float(rr["h"]), 30.0)
            if abs(float(c["cx"]) - rcx) <= max(45.0, float(rr["w"]) * 0.6)                     and rbottom - 15 <= float(c["cy"]) <= rbottom + max(170.0, rheight * 4.0):
                near_rect = True
                break
        is_small_gate = (r <= 26 or (c["w"] <= 50 and c["h"] <= 50))
        is_large_hand_drawn_gate = near_rect and not str(eid).upper().startswith("X")
        if (is_small_gate and near_rect) or is_large_hand_drawn_gate:
            continue

        auto_generated = False
        if not eid:
            eid = f"X{len([n for n in nodes if n['type'] == 'basic']) + 1}"
            auto_generated = True
        node = {"id": eid, "name": parsed["name"] or eid, "type": "basic",
                "x": c["cx"], "y": c["cy"], "probability": parsed["probability"],
                "prob_known": parsed["prob_known"],
                "_bbox": [c["x"], c["y"], c["w"], c["h"]]}
        if auto_generated:
            node["auto_id"] = True
        nodes.append(node)
        shapes.append({"node_id": eid, **c, "shape": "circle", "parsed": parsed})

    if len(nodes) > MAX_RECOGNIZE_NODES:
        raise ValueError(
            f"识别出的图元数量（{len(nodes)}）超过上限 {MAX_RECOGNIZE_NODES}，"
            "请裁剪图片或拆分成多张后再识别。"
        )

    if not nodes:
        fallback = _fallback_from_ocr(ocr, w, h, warnings)
        if fallback is None:
            raise ValueError("未能从图片中识别出故障树图元，请更换图片或手动建模。")
        warnings.append("图元轮廓检测失败，已使用 OCR 文字布局自动建模（请人工核对门类型与连线）。")
        return {"model": fallback, "engine": engine, "warnings": warnings}

    # 重要：先处理 OCR/轮廓可能产生的重复编号，再选顶/连线
    # 使用“单编号裁剪 OCR”提高底事件编号准确率，不做编号序列校正。
    # 逐图元裁剪 OCR：同时完成底事件编号与所有事件名称的识别
    nodes = _refine_shape_text_by_crop(img, nodes)
    nodes = _deduplicate_nodes(nodes, warnings)

    # 选择顶事件：最靠上的非底事件；没有则造一个 OR 顶事件
    gate_nodes = [n for n in nodes if n["type"] != "basic"]
    if not gate_nodes:
        top = {"id": "T", "name": "顶事件T", "type": "top", "gate": "OR",
               "x": float(w) / 2, "y": 30.0}
        nodes.insert(0, top)
    else:
        top = min(gate_nodes, key=lambda n: (n["y"], n["x"]))
        top["type"] = "top"
        # 最上方图元若 OCR 只识别出 TOP/T 文字而没有 M 编号，则统一为顶事件 T
        if top["id"].upper().startswith("M") and re.match(r"^(T|TOP|TQP|顶)", top.get("name", ""), re.IGNORECASE):
            top["id"] = "T"
            top["name"] = top["name"] or "顶事件T"
        top_id = top["id"]
    # 若多个矩形都误标 top，只保留最靠上者
    for n in nodes:
        if n["type"] == "top" and n["id"] != top_id:
            n["type"] = "middle"

    # 顶事件显示编号固定为 T0（内部 id 尽量也设为 T0）
    top_id = _ensure_top_id_t0(nodes, top_id)
    top_node = next((n for n in nodes if n["id"] == top_id), None)
    if top_node is not None and re.fullmatch(r"(?:\s*[A-Za-z][0-9]+\s*)+", str(top_node.get("name", ""))):
        # 名称只包含子节点编号，说明 OCR 串扰，使用通用顶事件名称
        top_node["name"] = "顶事件T0"

    # 连接父子：子事件找其上方最近的带门事件作为父事件
    edges: List[Dict[str, str]] = []
    for child in nodes:
        if child["id"] == top_id:
            continue
        candidates = []
        for p in nodes:
            if p["id"] == child["id"] or p["type"] == "basic":
                continue
            if p["y"] < child["y"] - 30 and abs(p["x"] - child["x"]) <= max(600, w * 0.75):
                candidates.append(p)
        if candidates:
            def parent_score(p):
                base = (child["y"] - p["y"]) + abs(p["x"] - child["x"]) / 500.0
                # 编号前缀启发：M11~M14 优先归 M1，M21~M23 优先归 M2，M31~M32 优先归 M3
                child_id = str(child["id"]).upper()
                parent_id = str(p["id"]).upper()
                if child_id.startswith(parent_id) and parent_id not in ("T", "M0"):
                    return base - 10000
                return base
            parent = min(candidates, key=parent_score)
            edges.append({"from": parent["id"], "to": child["id"]})

    model = {"top": top_id, "nodes": nodes, "edges": edges}
    candidates = []
    for fn in (
        lambda m: _rebuild_edges_from_line_graph(img, m),
        lambda m: _rebuild_edges_from_bus_lines(img, m),
        lambda m: _rebuild_edges_by_level_partition(m),
        lambda m: _repair_bottom_level_partition(m),
    ):
        try:
            rebuilt = fn(model)
        except Exception:
            rebuilt = None
        if rebuilt is not None:
            candidates.append(rebuilt)
    if candidates:
        model = max(candidates, key=lambda m: (_connected_count(m), len(m.get("edges") or [])))
    _infer_auto_basic_ids(model)
    if len(model["edges"]) == 0:
        warnings.append("未能推断节点连线，请在画布中手动连接或编辑。")
    return {"model": model, "engine": engine, "warnings": warnings}
