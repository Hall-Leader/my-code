# -*- coding: utf-8 -*-
"""
================================================================================
【模块】安全与会话支撑（输入代码）
--------------------------------------------------------------------------------
职责：
 1. 可选 API Token 认证（环境变量 FTA_API_TOKEN）；
 2. 浏览器会话隔离：每个会话（cookie）拥有独立的故障树模型；
 3. 模型版本号：拒绝旧版本请求覆盖新模型；
 4. 轻量内存限流（按客户端 IP + 接口）；
 5. 上传 / 图片 / 识图资源上限常量；
 6. 内部错误编号（只回显编号，不回显内部异常内容）。

设计约束：
 - 本模块不依赖 Flask，便于单元测试；
 - 所有状态保存在进程内（单进程部署）；多进程部署需要共享存储，
   详见 README_DEPLOY.md 的“单进程 / 会话模型”说明。
================================================================================
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, Optional, Tuple


# ------------------------------------------------------------------------------
# 环境变量解析（非法值一律回退默认值，不允许启动期崩溃）
# ------------------------------------------------------------------------------
def env_int(name: str, default: int, minimum: int = 0) -> int:
    """读取整数环境变量；非法值回退默认值。"""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def env_bool(name: str, default: bool = False) -> bool:
    """读取布尔环境变量（1/true/yes/on 视为真）。"""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def new_error_id() -> str:
    """生成短错误编号：客户端只看到编号，详情写服务器日志。"""
    return secrets.token_hex(4)


# ------------------------------------------------------------------------------
# 资源上限（可用环境变量覆盖）
# ------------------------------------------------------------------------------
MAX_UPLOAD_MB = env_int("FTA_MAX_UPLOAD_MB", 20, minimum=1)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
# 图片像素总上限（默认 2400 万像素，约 6000x4000）
MAX_IMAGE_PIXELS = env_int("FTA_MAX_IMAGE_PIXELS", 24_000_000, minimum=100_000)
# OCR 文本块 / 识别图元 / 返回节点数上限
MAX_OCR_ITEMS = env_int("FTA_MAX_OCR_ITEMS", 400, minimum=10)
MAX_SHAPES = env_int("FTA_MAX_SHAPES", 400, minimum=10)
MAX_RECOGNIZE_NODES = env_int("FTA_MAX_RECOGNIZE_NODES", 400, minimum=10)
# 识图并发数上限
MAX_RECOGNIZE_CONCURRENCY = env_int("FTA_RECOGNIZE_CONCURRENCY", 2, minimum=1)


# ------------------------------------------------------------------------------
# 1. 可选 API Token 认证
# ------------------------------------------------------------------------------
class AuthGuard:
    """
    设置环境变量 FTA_API_TOKEN 后，所有 /api 接口（/api/health 除外）
    都必须携带正确的令牌：
        X-FTA-Token: <token>
     或 Authorization: Bearer <token>

    未设置该变量时保持“单用户本机工具”模式（默认只监听 127.0.0.1）。
    """

    ENV_NAME = "FTA_API_TOKEN"

    def token(self) -> str:
        return (os.environ.get(self.ENV_NAME) or "").strip()

    @property
    def required(self) -> bool:
        return bool(self.token())

    def check(self, supplied: Optional[str]) -> bool:
        """恒定时间比较，避免时序侧信道。未配置令牌时始终通过。"""
        token = self.token()
        if not token:
            return True
        return hmac.compare_digest(str(supplied or ""), token)

    @staticmethod
    def extract(headers: Any) -> str:
        """从请求头提取令牌（不读取 URL 查询串，避免令牌进访问日志）。"""
        value = ""
        try:
            value = str(headers.get("X-FTA-Token") or "").strip()
        except Exception:  # noqa: BLE001 —— 非标准 headers 对象时忽略
            value = ""
        if not value:
            try:
                auth = str(headers.get("Authorization") or "").strip()
            except Exception:  # noqa: BLE001
                auth = ""
            if auth.lower().startswith("bearer "):
                value = auth[7:].strip()
        return value


# ------------------------------------------------------------------------------
# 2. 会话 cookie 签名
# ------------------------------------------------------------------------------
class SessionSigner:
    """
    生成 / 校验浏览器会话 id（HMAC-SHA256 签名，防止伪造 cookie）。

    生产环境建议设置 FTA_SECRET_KEY，这样重启服务后旧 cookie 仍然有效；
    未设置时每次启动随机生成密钥（重启后所有会话模型重置，属于安全默认）。
    """

    COOKIE_NAME = "fta_sid"
    ENV_NAME = "FTA_SECRET_KEY"
    _SID_RE = re.compile(r"^[0-9a-f]{32}$")

    def __init__(self) -> None:
        self._fallback = secrets.token_bytes(32)

    def _secret(self) -> bytes:
        value = (os.environ.get(self.ENV_NAME) or "").strip()
        return value.encode("utf-8") if value else self._fallback

    @staticmethod
    def new_id() -> str:
        return secrets.token_hex(16)

    def _mac(self, sid: str) -> str:
        return hmac.new(self._secret(), sid.encode("utf-8"), hashlib.sha256).hexdigest()[:32]

    def sign(self, sid: str) -> str:
        return f"{sid}.{self._mac(sid)}"

    def verify(self, value: Optional[str]) -> Optional[str]:
        """校验 cookie 值，合法则返回会话 id，否则返回 None。"""
        if not value or "." not in value:
            return None
        sid, _, mac = value.rpartition(".")
        if not self._SID_RE.match(sid or ""):
            return None
        if not hmac.compare_digest(mac, self._mac(sid)):
            return None
        return sid


# ------------------------------------------------------------------------------
# 3. 按会话保存模型（替代原来的进程级全局 _CURRENT_MODEL）
# ------------------------------------------------------------------------------
class SessionModelStore:
    """
    会话 -> (模型, 版本号) 的线程安全存储。

    版本号语义：
      - POST 时携带 base_version（客户端认为服务器当前版本）；
      - base_version < 当前版本  -> 视为旧请求，拒绝写入（409）；
      - base_version >= 当前版本 -> 接受，版本号 = max(base, current) + 1。
    这样即使旧请求晚到，也不会覆盖新模型。
    """

    def __init__(
        self,
        factory: Callable[[], Dict[str, Any]],
        max_sessions: Optional[int] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._factory = factory
        self._max_sessions = max_sessions or env_int("FTA_MAX_SESSIONS", 256, minimum=1)
        self._ttl = ttl_seconds or env_int("FTA_SESSION_TTL", 8 * 3600, minimum=60)
        self._lock = threading.Lock()
        self._data: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    # -- 内部工具 ---------------------------------------------------------
    def _new_state(self) -> Dict[str, Any]:
        return {"model": self._factory(), "version": 1, "updated": time.time()}

    def _prune_locked(self) -> None:
        now = time.time()
        expired = [sid for sid, st in self._data.items() if now - st["updated"] > self._ttl]
        for sid in expired:
            self._data.pop(sid, None)
        while len(self._data) > self._max_sessions:
            self._data.popitem(last=False)

    def _touch_locked(self, sid: str) -> Dict[str, Any]:
        self._prune_locked()
        state = self._data.get(sid)
        if state is None:
            state = self._new_state()
            self._data[sid] = state
        else:
            state["updated"] = time.time()
            self._data.move_to_end(sid)
        return state

    # -- 对外接口 ---------------------------------------------------------
    def get(self, sid: str) -> Tuple[Dict[str, Any], int]:
        with self._lock:
            state = self._touch_locked(sid)
            return state["model"], int(state["version"])

    def set_model(
        self,
        sid: str,
        model: Dict[str, Any],
        base_version: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], int, bool]:
        """
        写入模型。
        返回 (模型, 版本号, 是否接受)。不接受时返回的是服务器当前模型与版本。
        """
        with self._lock:
            state = self._touch_locked(sid)
            current = int(state["version"])
            if base_version is not None:
                try:
                    base = int(base_version)
                except (TypeError, ValueError):
                    base = current
                if base < current:
                    return state["model"], current, False
                if base > current:
                    # 服务器重启 / 会话过期后客户端版本更高，接受并顺延编号
                    current = base
            state["model"] = model
            state["version"] = current + 1
            state["updated"] = time.time()
            return state["model"], int(state["version"]), True

    def replace(self, sid: str, model: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """整体替换模型（载入示例 / AI 识图结果），并提升版本号。"""
        with self._lock:
            state = self._touch_locked(sid)
            state["model"] = model
            state["version"] = int(state["version"]) + 1
            state["updated"] = time.time()
            return state["model"], int(state["version"])

    def drop(self, sid: str) -> None:
        with self._lock:
            self._data.pop(sid, None)

    def size(self) -> int:
        with self._lock:
            return len(self._data)


# ------------------------------------------------------------------------------
# 4. 轻量限流（滑动窗口，按 IP + 用途）
# ------------------------------------------------------------------------------
class RateLimiter:
    """滑动窗口限流器：同一 key 在 window_seconds 内最多 limit 次。"""

    def __init__(self, limit: Optional[int] = None, window_seconds: Optional[int] = None) -> None:
        self.limit = limit or env_int("FTA_RATE_LIMIT", 120, minimum=1)
        self.window = window_seconds or env_int("FTA_RATE_WINDOW", 60, minimum=1)
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            if len(self._hits) > 4096:  # 防止大量随机 IP 撑爆内存
                self._hits.clear()
            queue = self._hits.setdefault(key, deque())
            while queue and now - queue[0] > self.window:
                queue.popleft()
            if len(queue) >= self.limit:
                return False
            queue.append(now)
            return True

    def retry_after(self) -> int:
        return int(self.window)
