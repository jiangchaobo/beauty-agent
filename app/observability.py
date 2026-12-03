"""可观测性：trace_id 贯穿、结构化日志、PII 脱敏、关键指标、成本与精确 token。"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# trace_id 用 ContextVar 贯穿一条请求链路，异步/多线程下也不会串
_trace_id: ContextVar[str] = ContextVar("trace_id", default="")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("beauty-agent")

_PHONE_RE = re.compile(r"(1[3-9]\d)(\d{4})(\d{4})")
_ID_RE = re.compile(r"(\d{6})(19|20)\d{2}(\d{2})(\d{2})\d{3}[\dXx]")


def mask_pii(text: str) -> str:
    """PII 脱敏：手机号、身份证号在进日志前先打码。"""
    text = _PHONE_RE.sub(r"\1****\3", text)
    text = _ID_RE.sub(r"\1********\3", text)
    return text


def new_trace_id() -> str:
    tid = uuid.uuid4().hex[:12]
    _trace_id.set(tid)
    return tid


def get_trace_id() -> str:
    return _trace_id.get()


def log(event: str, level: str = "info", **fields: Any) -> None:
    """结构化日志，自动带 trace_id，字段值统一脱敏。"""
    safe = {k: mask_pii(str(v)) for k, v in fields.items()}
    payload = json.dumps({"event": event, "trace_id": get_trace_id(), **safe}, ensure_ascii=False)
    getattr(logger, level)("%s", payload)


@dataclass
class Metrics:
    """单次任务的关键指标。生产环境应上报到 Prometheus/监控平台。"""
    trace_id: str
    llm_calls: int = 0
    llm_failures: int = 0
    tool_calls: int = 0
    tool_failures: int = 0
    retries: int = 0
    degradations: list[str] = field(default_factory=list)
    start_ts: float = field(default_factory=time.monotonic)
    estimated_tokens: int = 0
    exact_tokens: int = 0          # API 返回的精确 token（真实模式）
    cost_cny: float = 0.0          # 按官方定价表累计的精确成本

    def latency_ms(self) -> int:
        return int((time.monotonic() - self.start_ts) * 1000)

    def snapshot(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "latency_ms": self.latency_ms(),
            "llm_calls": self.llm_calls,
            "llm_failures": self.llm_failures,
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "retries": self.retries,
            "degradations": self.degradations,
            "estimated_tokens": self.estimated_tokens,
            "exact_tokens": self.exact_tokens,
            "cost_cny": round(self.cost_cny, 6),
        }
