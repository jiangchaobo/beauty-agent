"""护栏：令牌桶限流（全局+会话）、请求级幂等去重。

生产环境应将内存存储替换为 Redis（多实例共享），本实现保证单机可直接运行验证。
幂等键设计：hash(session_id + 规范化输入 + 时间桶)，时间桶内重复请求直接返回缓存结果，
避免重复烧 token；窗口过后允许合理重试，不永久阻断。
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from config import settings


@dataclass
class TokenBucket:
    capacity: float
    refill_rate: float
    tokens: float = 0.0
    last_refill: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.tokens = self.capacity

    def allow(self, cost: float = 1.0) -> bool:
        """线程安全地取令牌。不足则拒绝（快速失败，不排队）。"""
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False


class RateLimiter:
    """两级限流：全局 + 会话。生产改 Redis 滑动窗口。"""
    def __init__(self) -> None:
        self._global = TokenBucket(settings.rate_limit_global, settings.rate_limit_global_refill)
        self._sessions: dict[str, TokenBucket] = {}
        self._lock = threading.Lock()

    def _session_bucket(self, session_id: str) -> TokenBucket:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = TokenBucket(
                    settings.rate_limit_session, settings.rate_limit_session_refill
                )
            return self._sessions[session_id]

    def check(self, session_id: str) -> tuple[bool, str]:
        if not self._global.allow():
            return False, "global_rate_limited"
        if not self._session_bucket(session_id).allow():
            return False, "session_rate_limited"
        return True, ""


@dataclass
class CacheEntry:
    result: dict[str, Any]
    created_at: float


class IdempotencyGuard:
    """请求级幂等：同一会话、同一输入在时间桶内返回缓存结果。"""
    WINDOW_S = 300  # 5 分钟去重窗口

    def __init__(self) -> None:
        self._cache: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", "", text).strip().lower()

    def make_key(self, session_id: str, user_input: str) -> str:
        bucket = int(time.time()) // self.WINDOW_S
        raw = f"{session_id}:{self._normalize(user_input)}:{bucket}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._cache.get(key)
            if entry and time.time() - entry.created_at < self.WINDOW_S:
                return entry.result
            if entry:
                self._cache.pop(key, None)
            return None

    def put(self, key: str, result: dict[str, Any]) -> None:
        with self._lock:
            # 简易容量控制：超过 1000 条清理过期项，防止内存无限增长
            if len(self._cache) >= 1000:
                now = time.time()
                expired = [k for k, v in self._cache.items() if now - v.created_at >= self.WINDOW_S]
                for k in expired:
                    self._cache.pop(k, None)
            self._cache[key] = CacheEntry(result=result, created_at=time.time())


rate_limiter = RateLimiter()
idempotency_guard = IdempotencyGuard()
