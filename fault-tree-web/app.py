# -*- coding: utf-8 -*-
"""
================================================================================
【模块】Flask 后端主程序（B/S 架构入口，输入/输出代码）
--------------------------------------------------------------------------------
职责：
 1. 托管网页前端（templates/index.html + static/）
 2. 提供 REST API：模型保存、图片识别、7 类计算
 3. 安全边界（对应代码审阅 第 1、2、5、7、11 项）：
      - 默认只监听 127.0.0.1（FTA_HOST 可改）；
      - 设置 FTA_API_TOKEN 后所有 /api 接口都要令牌（/api/health 除外）；
      - 每个浏览器会话（签名 cookie）拥有独立模型，带版本号防旧请求覆盖；
      - 上传大小 / 图片像素 / 识图并发 / 计算与识图限流；
      - 非法输入统一返回 4xx；内部错误只回显错误编号，不返回 traceback；
 4. 计算结果全部以文本形式返回网页，不产生外部文件

在 PyCharm 中直接运行本文件即可（Run / Debug）。
================================================================================
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # 禁止生成 __pycache__，保持项目目录干净

import copy
import json
import logging
import os
import socket
import threading
from typing import Any, Dict, List, Optional

from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import fta_algorithm as algo
from fta_model import ModelError, collect_basic_events, make_demo_model, missing_basic_events, normalize_model
from recognizer import ImageTooLargeError, get_recognizer_status, recognize_fault_tree_image
from security import (
    MAX_RECOGNIZE_CONCURRENCY,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    AuthGuard,
    RateLimiter,
    SessionModelStore,
    SessionSigner,
    env_int,
    new_error_id,
)

# ------------------------------------------------------------------------------
# 应用程序初始化（输入代码）
# ------------------------------------------------------------------------------
logging.basicConfig(
    level=os.environ.get("FTA_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_log = logging.getLogger("fault-tree-web")

app = Flask(__name__)
# 上传大小上限（超过上限 Flask 直接返回 413）
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.json.ensure_ascii = False

# 应用级安全组件：全部保存在进程内（单进程部署），详见 README_DEPLOY.md
AUTH = AuthGuard()
SIGNER = SessionSigner()
STORE = SessionModelStore(make_demo_model)
CALC_LIMITER = RateLimiter(limit=env_int("FTA_CALC_RATE_LIMIT", 120), window_seconds=60)
RECOGNIZE_LIMITER = RateLimiter(limit=env_int("FTA_RECOGNIZE_RATE_LIMIT", 12), window_seconds=60)
RECOGNIZE_SEMAPHORE = threading.BoundedSemaphore(MAX_RECOGNIZE_CONCURRENCY)

# 默认只监听本机回环地址；需要局域网/服务器访问时显式设置 FTA_HOST=0.0.0.0
DEFAULT_HOST = "127.0.0.1"


# ------------------------------------------------------------------------------
# 会话与请求辅助（输入代码）
# ------------------------------------------------------------------------------
def _client_sid() -> str:
    """读取签名会话 cookie；没有或非法时本次请求内新建会话 id。"""
    sid = SIGNER.verify(request.cookies.get(SIGNER.COOKIE_NAME))
    if not sid:
        sid = getattr(g, "fta_sid", None) or SessionSigner.new_id()
    g.fta_sid = sid
    return sid


def _json_body() -> Dict[str, Any]:
    """严格解析 JSON 请求体；非法 JSON 抛 ModelError（HTTP 400）。"""
    raw = request.get_data(cache=True)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ModelError("请求体不是合法的 JSON") from exc
    if not isinstance(data, dict):
        raise ModelError("请求体必须是 JSON 对象")
    return data


def _request_version(payload: Dict[str, Any]) -> Optional[int]:
    """读取客户端携带的模型版本号（可能为 None）。"""
    value = payload.get("version", payload.get("base_version"))
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _client_key(kind: str) -> str:
    return f"{kind}:{request.remote_addr or 'unknown'}"


def _too_many(retry_after: int):
    resp = jsonify(ok=False, error="请求过于频繁，请稍后重试", retry_after=retry_after)
    resp.status_code = 429
    resp.headers["Retry-After"] = str(retry_after)
    return resp


# ------------------------------------------------------------------------------
# 请求前置校验：认证 / 限流 / 会话（输入代码）
# ------------------------------------------------------------------------------
@app.before_request
def _guard_api():
    if not request.path.startswith("/api/"):
        return None
    if request.path == "/api/health":
        return None

    if not AUTH.check(AuthGuard.extract(request.headers)):
        return jsonify(
            ok=False,
            auth_required=True,
            error="未授权：请在页面“访问令牌”弹窗中填写 FTA_API_TOKEN 配置的令牌",
        ), 401

    _client_sid()

    if request.path == "/api/recognize":
        if not RECOGNIZE_LIMITER.allow(_client_key("recognize")):
            return _too_many(RECOGNIZE_LIMITER.retry_after())
    elif request.path.startswith("/api/calculate/"):
        if not CALC_LIMITER.allow(_client_key("calculate")):
            return _too_many(CALC_LIMITER.retry_after())
    return None


# ------------------------------------------------------------------------------
# 响应后处理（输出代码）
# ------------------------------------------------------------------------------
@app.after_request
def _finalize_response(resp):
    # 首次访问 API 时签发会话 cookie（HMAC 签名，防止伪造）
    sid = getattr(g, "fta_sid", None)
    if sid and request.path.startswith("/api/") and request.path != "/api/health":
        current = request.cookies.get(SIGNER.COOKIE_NAME)
        signed = SIGNER.sign(sid)
        if current != signed:
            resp.set_cookie(
                SIGNER.COOKIE_NAME, signed,
                httponly=True, samesite="Lax", path="/",
                # HTTPS 部署时可通过 FTA_COOKIE_SECURE=1 打开 Secure
                secure=os.environ.get("FTA_COOKIE_SECURE", "") in ("1", "true", "yes"),
            )

    # 禁止浏览器缓存模型/页面/静态资源，避免刷新后仍显示旧模型或旧前端脚本
    path = request.path or ""
    if path.startswith(("/api/", "/static/")) or path in ("/", "/index.html"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"

    # 基础安全响应头（纵深防御：即使出现 XSS，也难以加载外部脚本）
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'",
    )
    return resp


# ------------------------------------------------------------------------------
# 统一异常处理（输入代码）
#   - ModelError       -> 400，消息可直接展示给用户
#   - ValueError 等    -> 400，只给通用提示 + 错误编号（详情写日志）
#   - RequestEntityTooLarge -> 413
#   - 其它异常         -> 500，只给通用提示 + 错误编号
# ------------------------------------------------------------------------------
def _wants_json() -> bool:
    return bool((request.path or "").startswith("/api/"))


@app.errorhandler(ModelError)
def _handle_model_error(exc: ModelError):
    return jsonify(ok=False, error=str(exc)), 400


@app.errorhandler(ImageTooLargeError)
def _handle_image_too_large(exc: ImageTooLargeError):
    return jsonify(ok=False, error=str(exc)), 413


@app.errorhandler(RequestEntityTooLarge)
def _handle_request_too_large(exc: RequestEntityTooLarge):
    return jsonify(
        ok=False,
        error=f"上传内容过大：单个请求最大允许 {MAX_UPLOAD_MB} MB",
    ), 413


def _handle_bad_value(exc: Exception):
    """非法数值 / 类型：返回 400，但不把内部细节暴露给客户端。"""
    if not _wants_json():
        return "请求无法处理", 400
    error_id = new_error_id()
    _log.warning("请求数据不合法 error_id=%s: %s", error_id, exc)
    return jsonify(
        ok=False,
        error="输入数据不合法，请检查模型结构、事件编号与概率取值后重试。",
        error_id=error_id,
    ), 400


app.register_error_handler(ValueError, _handle_bad_value)
app.register_error_handler(TypeError, _handle_bad_value)
app.register_error_handler(OverflowError, _handle_bad_value)
app.register_error_handler(ArithmeticError, _handle_bad_value)


@app.errorhandler(HTTPException)
def _handle_http_error(exc: HTTPException):
    if _wants_json():
        code = exc.code or 500
        friendly = {404: "接口不存在", 405: "请求方法不允许", 400: "请求格式不正确"}.get(code)
        return jsonify(ok=False, error=friendly or exc.description or "请求失败"), code
    return exc.get_response()


@app.errorhandler(Exception)
def _handle_unexpected(exc: Exception):
    error_id = new_error_id()
    _log.exception("未处理异常 error_id=%s", error_id)
    if _wants_json():
        return jsonify(
            ok=False,
            error=f"服务器内部错误，请稍后重试（错误编号：{error_id}）",
            error_id=error_id,
        ), 500
    return f"服务器内部错误，请稍后重试（错误编号：{error_id}）", 500


# ------------------------------------------------------------------------------
# 页面路由（输出代码）
# ------------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/index.html")
@app.route("/templates/index.html")
def index_compat():
    """兼容用户直接访问 /index.html 的旧习惯（输出代码）。"""
    from flask import redirect
    return redirect("/")


@app.route("/api/health")
def health():
    return jsonify(
        ok=True,
        service="fault-tree-web",
        recognizer=get_recognizer_status(),
        auth={"required": AUTH.required},
        limits={
            "max_upload_mb": MAX_UPLOAD_MB,
            "recognize_concurrency": MAX_RECOGNIZE_CONCURRENCY,
        },
    )


# ------------------------------------------------------------------------------
# 模型 API（输入输出代码）——按会话隔离 + 版本号
# ------------------------------------------------------------------------------
@app.route("/api/model", methods=["GET"])
def get_model():
    stored, version = STORE.get(g.fta_sid)
    # 深拷贝后再规范化：避免多个请求同时修改同一份会话模型字典
    model = normalize_model(copy.deepcopy(stored))
    return jsonify(ok=True, model=model, version=version,
                   missing=missing_basic_events(model))


@app.route("/api/model", methods=["POST"])
def post_model():
    payload = _json_body()
    raw_model = payload.get("model")
    if not isinstance(raw_model, dict):
        raise ModelError("请求体必须包含 model 对象")
    model = normalize_model(raw_model)

    stored, version, accepted = STORE.set_model(
        g.fta_sid, model, base_version=_request_version(payload)
    )
    if not accepted:
        # 旧请求晚到时拒绝写入，客户端拿到服务器当前模型与版本后重试。
        current_model = normalize_model(copy.deepcopy(stored))
        return jsonify(
            ok=False,
            conflict=True,
            error="模型版本冲突：该请求基于旧版本，已被拒绝。",
            model=current_model,
            version=version,
            missing=missing_basic_events(current_model),
        ), 409

    return jsonify(ok=True, model=model, version=version,
                   missing=missing_basic_events(model))


@app.route("/api/demo", methods=["POST"])
def demo_model():
    """载入内置演示故障树（输入代码）。"""
    model = make_demo_model()
    _stored, version = STORE.replace(g.fta_sid, model)
    return jsonify(ok=True, model=model, version=version)


# ==============================================================================
# 图片识别模块 API（输入代码，AI 识图）
# ==============================================================================
@app.route("/api/recognize", methods=["POST"])
def recognize():
    """
    输入：multipart/form-data 字段 image（PNG/JPG/BMP）。
    输出：识别出的模型、缺少的概率清单、识别引擎与警告。
    """
    if "image" not in request.files:
        return jsonify(ok=False, error="未收到图片，请选择故障树图片后上传"), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify(ok=False, error="未收到图片文件"), 400

    data = file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        return jsonify(ok=False, error="上传的图片为空，请重新选择文件"), 400
    if len(data) > MAX_UPLOAD_BYTES:
        return jsonify(
            ok=False, error=f"图片文件过大：最大允许 {MAX_UPLOAD_MB} MB"
        ), 413

    # 并发限制：识图会占用 OCR / 视觉大模型资源，不能无上限并行
    if not RECOGNIZE_SEMAPHORE.acquire(blocking=False):
        return _too_many(5)
    try:
        result = recognize_fault_tree_image(data)
        model = normalize_model(result.get("model") or make_demo_model())
        _stored, version = STORE.replace(g.fta_sid, model)
        return jsonify(ok=True, model=model, version=version,
                       engine=result.get("engine"),
                       missing=missing_basic_events(model),
                       warnings=result.get("warnings", []))
    except ImageTooLargeError as exc:
        return jsonify(ok=False, error=str(exc)), 413
    except (ModelError, ValueError) as exc:
        # 解码失败 / 未识别到图元等，属于可以直接告诉用户的输入问题
        return jsonify(ok=False, error=f"图片识别失败：{exc}"), 422
    except Exception:  # noqa: BLE001
        # 第三方引擎 / 网络错误：详情只写日志，客户端只拿到错误编号
        error_id = new_error_id()
        _log.exception("图片识别异常 error_id=%s", error_id)
        return jsonify(
            ok=False,
            error=f"图片识别失败，请重试或更换图片（错误编号：{error_id}）",
            error_id=error_id,
        ), 422
    finally:
        RECOGNIZE_SEMAPHORE.release()


# ==============================================================================
# 计算 API（计算代码 + 输出代码）
# ==============================================================================
def _readable_set(cut: str) -> str:
    """计算输出只显示事件编号，不显示底事件名称说明，例如 (X1*X2)。"""
    return f"({cut})"


def _set_lines(sets: List[str]) -> str:
    if not sets:
        return "（空集）"
    if len(sets) == 1:
        return _readable_set(sets[0])
    return chr(10).join(f"{i}、{_readable_set(c)}" for i, c in enumerate(sets, 1))


def _ensure_structure(model: Dict[str, Any]):
    problems = algo.check_structure(model)
    if problems:
        raise ModelError(f"事故树结构不完整，请检查节点：（{problems}）")


def _ensure_probabilities(model: Dict[str, Any]):
    missing = missing_basic_events(model)
    if missing:
        ids = "、".join(b["id"] for b in missing)
        raise ModelError(f"以下底事件缺少发生概率：{ids}。请右键底事件或在弹窗中补充概率后再计算。")


def _fmt(value) -> str:
    return algo._dfmt(value)


def _current_model() -> Dict[str, Any]:
    """优先使用请求体里的最新模型，否则使用当前会话缓存模型。"""
    payload = _json_body()
    raw = payload.get("model")
    if isinstance(raw, dict):
        return normalize_model(raw)
    stored, _version = STORE.get(g.fta_sid)
    return normalize_model(copy.deepcopy(stored))


def _calc_response(title: str, text: str, data: Dict[str, Any], **extra):
    payload = {"ok": True, "title": title, "text": text, "data": data}
    payload.update(extra)
    return jsonify(payload)


@app.route("/api/calculate/cutsets", methods=["POST"])
def calc_cut_sets():
    """计算割集（全部 DNF 项）与最小割集（输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    all_cs = algo.all_cut_sets(model)
    min_cs = algo.min_cut_sets(model)
    text = (
        "【一、全部割集（布尔表达式展开，未吸收）】\n"
        + _set_lines(all_cs)
        + "\n\n【二、最小割集（FreeFta 吸收律结果）】\n"
        + _set_lines(min_cs)
        + "\n\n说明：FreeFta 菜单中的“最小割集”即第二部分的格式；"
          "同一结构下应完全一致。"
    )
    return _calc_response("割集与最小割集", text,
                          {"all_cut_sets": all_cs, "min_cut_sets": min_cs})


@app.route("/api/calculate/mincutsets", methods=["POST"])
def calc_min_cut_sets():
    """计算最小割集（输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    min_cs = algo.min_cut_sets(model)
    text = (
        f"最小割集共 {len(min_cs)} 组：\n"
        + _set_lines(min_cs)
        + "\n\n（格式与 FreeFta“最小割集”窗口一致）"
    )
    return _calc_response("最小割集", text, {"min_cut_sets": min_cs})


@app.route("/api/calculate/topprobability", methods=["POST"])
def calc_top_probability():
    """计算顶事件发生概率（计算代码/输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    _ensure_probabilities(model)
    cuts = algo.min_cut_sets(model)
    paths = algo.min_path_sets(model)
    use_paths = len(paths) < len(cuts)
    prob = algo.top_event_probability(model)
    text = (
        f"顶事件发生概率 P(T) = {_fmt(prob)}\n\n"
        f"采用 FreeFta 的算法：比较最小割集数({len(cuts)})与最小径集数({len(paths)})，"
        f"选取较少者（本次使用{'最小径集' if use_paths else '最小割集'}）做容斥原理精确展开。\n"
        f"最小割集数：{len(cuts)}\n最小径集数：{len(paths)}"
    )
    return _calc_response("顶事件发生概率", text, {
        "probability": _fmt(prob),
        "method": "path_sets" if use_paths else "cut_sets",
    })


@app.route("/api/calculate/structure", methods=["POST"])
def calc_structure_importance():
    """计算底事件结构重要度（计算代码/输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    chain = algo.structure_importance_chain(model)
    numeric = algo.numeric_structure_importance(model)
    basics = collect_basic_events(model)
    if numeric:
        lines = [f"{b['id']}：{numeric.get(b['id'], '')}" for b in basics]
        numeric_text = chr(10).join(lines)
    else:
        numeric_text = (f"底事件数量为 {len(basics)} 个，超过 22 个时已省略逐状态数值展开；"
                        "请参考上方的 FreeFta 定性比较链。")
    text = (
        "【FreeFta 定性比较链（与桌面版输出一致）】\n"
        + chain
        + "\n\n【数值结构重要度（补充真值表计算）】\n"
        + numeric_text
    )
    return _calc_response("底事件结构重要度", text,
                          {"freefta_chain": chain, "numeric": numeric})


@app.route("/api/calculate/probimportance", methods=["POST"])
def calc_prob_importance():
    """计算底事件概率重要度（计算代码/输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    _ensure_probabilities(model)
    ig = algo.probability_importance(model)
    ordered = sorted(ig.items(), key=lambda kv: (-kv[1], kv[0]))
    text = (
        "底事件概率重要度 I_g(i)（按从大到小排列）：\n"
        + "\n".join(f"{eid}：{_fmt(val)}" for eid, val in ordered)
        + "\n\n定义：I_g(i) = ∂P(T)/∂q_i（与 FreeFta“概率重要度”窗口一致）"
    )
    return _calc_response("底事件概率重要度", text, {
        "importance": {k: _fmt(v) for k, v in ig.items()},
        "ordered": [eid for eid, _ in ordered],
    })


@app.route("/api/calculate/criticalimportance", methods=["POST"])
def calc_critical_importance():
    """计算底事件关键（临界）重要度（计算代码/输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    _ensure_probabilities(model)
    ic = algo.critical_importance(model)
    ordered = sorted(ic.items(), key=lambda kv: (-kv[1], kv[0]))
    comparison = " > ".join(eid for eid, _ in ordered)
    text = (
        "底事件关键重要度 I_c(i)（按从大到小从左到右排列）：\n"
        + comparison
        + "\n\n明细：\n"
        + "\n".join(f"{eid}：{_fmt(val)}" for eid, val in ordered)
        + "\n\n定义：I_c(i) = q_i / P(T) × I_g(i)（与 FreeFta“临界重要度”一致）"
    )
    return _calc_response("底事件关键重要度", text, {
        "importance": {k: _fmt(v) for k, v in ic.items()},
        "ordered": [eid for eid, _ in ordered],
    }, comparison=comparison)


@app.route("/api/calculate/truthtable", methods=["POST"])
def calc_truth_table():
    """展示底事件与顶事件的真值表（计算代码/输出代码）。"""
    model = _current_model()
    _ensure_structure(model)
    tt = algo.truth_table(model)
    events = tt["events"]
    header = "序号\t" + "\t".join(events) + "\tT(顶事件)"
    lines = [header]
    for idx, row in enumerate(tt["rows"], 1):
        lines.append(f"{idx}\t" + "\t".join(str(v) for v in row))
    note = ""
    if tt["truncated"]:
        note = f"\n\n（真值表过大，仅显示前 {len(tt['rows'])} 行）"
    text = "底事件与顶事件真值表（0=不发生，1=发生）：\n" + "\n".join(lines) + note
    return _calc_response("底事件与顶事件真值表（哈希真值表）", text, tt)


# ------------------------------------------------------------------------------
# 运行入口（输出代码）
# ------------------------------------------------------------------------------
def get_lan_ip() -> str:
    """获取本机局域网 IP，供其他终端访问。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def print_startup_banner(host: str, port: int) -> None:
    ip = get_lan_ip()
    loopback = host in ("127.0.0.1", "localhost", "::1")
    print("\n" + "=" * 68)
    print("  网页版故障树计算程序（FreeFta 一致性内核）已启动")
    print("=" * 68)
    print(f"  监听地址：  {host}:{port}")
    print(f"  本机访问：  http://127.0.0.1:{port}")
    if loopback:
        print("  当前只允许本机访问（安全默认）。")
        print("  如需局域网访问：设置 FTA_HOST=0.0.0.0，并建议同时设置 FTA_API_TOKEN。")
    elif ip != "127.0.0.1":
        print(f"  局域网访问：http://{ip}:{port}")
        print("  其他终端请在浏览器输入上面的局域网地址。")
        if not AUTH.required:
            print("  ⚠ 当前未启用 API 令牌（FTA_API_TOKEN），请勿直接暴露到公网。")
        else:
            print("  已启用 API 令牌：首次访问需在页面中填写令牌。")
    print("=" * 68 + "\n")


def create_app() -> Flask:
    return app


if __name__ == "__main__":
    port = env_int("FTA_PORT", 8000, minimum=1)
    host = os.environ.get("FTA_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST
    print_startup_banner(host, port)
    # debug=False 用于生产/局域网；PyCharm 调试时如需热重载可设 FTA_DEBUG=1
    app.run(host=host, port=port, debug=os.environ.get("FTA_DEBUG") == "1")
