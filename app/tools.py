"""工具集：只读 L0 工具，带 JSON Schema、显式失败返回、结果截断、脱敏日志。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from app.observability import Metrics, log
from app.vectorstore import KnowledgeStore

MAX_RESULT_CHARS = 4000


class BudgetExceeded(Exception):
    """成本/步数/墙钟超限，终止类异常。"""


def _truncate(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"...[truncated {len(text) - limit} chars]"


# 工具 JSON Schema（OpenAI function calling 兼容格式；各平台字段名有差异，以所用平台文档为准
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "检索医美项目知识库。当用户询问项目原理、适应症、风险、价格、术后护理时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词，如'痘坑 适合项目'"},
                    "top_k": {"type": "integer", "description": "返回条数1-5", "minimum": 1, "maximum": 5, "default": 3},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_store_info",
            "description": "查询门店地址、电话、营业时间。仅在用户明确询问门店信息时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "门店名或区域关键词，如'倪家桥'"},
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]


class ToolRegistry:
    def __init__(self, store: KnowledgeStore, stores_path: str, metrics: Metrics) -> None:
        self.store = store
        self.metrics = metrics
        with Path(stores_path).open("r", encoding="utf-8") as f:
            self.stores = json.load(f)
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "search_knowledge": self.search_knowledge,
            "get_store_info": self.get_store_info,
        }

    def search_knowledge(self, query: str, top_k: int = 3) -> dict[str, Any]:
        try:
            items = self.store.search(query, top_k=min(int(top_k), 5))
            raw = _truncate(json.dumps(items, ensure_ascii=False))
            log("tool_search_knowledge_ok", count=len(items))
            return {"ok": True, "items": items, "raw": raw}
        except Exception as exc:  # noqa: BLE001 - 结构化失败，不抛异常到上层
            log("tool_search_knowledge_failed", level="warning", err=type(exc).__name__)
            return {"ok": False, "error": "unavailable", "message": "知识库检索暂时不可用"}

    def get_store_info(self, keyword: str = "") -> dict[str, Any]:
        try:
            matches = [s for s in self.stores if not keyword or keyword in s["name"] or keyword in s["address"]]
            raw = _truncate(json.dumps(matches, ensure_ascii=False))
            log("tool_get_store_info_ok", count=len(matches), keyword=keyword)
            return {"ok": True, "stores": matches, "raw": raw}
        except Exception as exc:  # noqa: BLE001
            log("tool_get_store_info_failed", level="warning", err=type(exc).__name__)
            return {"ok": False, "error": "unavailable", "message": "门店查询暂时不可用"}

    def invoke(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.metrics.tool_calls += 1
        handler = self._handlers.get(name)
        if handler is None:
            self.metrics.tool_failures += 1
            log("tool_not_found", level="warning", name=name)
            return {"ok": False, "error": "unknown_tool", "message": f"工具 {name} 不存在"}
        try:
            result = handler(**(arguments or {}))
            if not result.get("ok"):
                self.metrics.tool_failures += 1
            return result
        except Exception as exc:  # noqa: BLE001
            self.metrics.tool_failures += 1
            log("tool_invoke_error", level="warning", name=name, err=str(exc)[:120])
            return {"ok": False, "error": "bad_arguments", "message": "工具参数错误"}
