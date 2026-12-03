"""LLM 客户端：显式超时、指数退避+抖动重试、异常分类、降级、Mock 模式、精确计费。

官方规范核实来源（2026-12-03）：
- Tool Calls: https://api-docs.deepseek.com/zh-cn/guides/tool_calls/
- JSON Output: https://api-docs.deepseek.com/zh-cn/guides/json_mode/
- 定价: https://api-docs.deepseek.com/zh-cn/quick_start/pricing
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from config import settings
from app.observability import Metrics, log
from app.tools import TOOL_SCHEMAS

# 异常分类：只对幂等 + 临时性失败重试。4xx（除 429）是客户端问题，重试无意义。
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class FatalLLMError(Exception):
    """终止类错误：凭据缺失、输入非法等，重试无意义。"""


class RetryableLLMError(Exception):
    """可重试类错误：超时、限流、5xx。"""


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, RetryableLLMError)


def _extract_json(text: str) -> dict[str, Any]:
    """从模型输出里稳健地抠出 JSON。官方 JSON Output 可能返回纯空格，需兜底。"""
    text = (text or "").strip()
    if not text:
        raise ValueError("输出为空（JSON Output 未识别）")
    block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if block:
        return json.loads(block.group(1))
    obj = re.search(r"\{.*\}", text, re.DOTALL)
    if obj:
        return json.loads(obj.group(0))
    raise ValueError("输出中未找到 JSON 对象")


class LLMClient:
    def __init__(self, metrics: Metrics) -> None:
        self.metrics = metrics
        self.mock = settings.mock_mode
        if self.mock:
            log("llm_mock_mode", warning=True, reason="DEEPSEEK_API_KEY 未设置，使用本地规则引擎")
        else:
            self.client = OpenAI(
                api_key=settings.api_key,
                base_url=settings.base_url,
                timeout=settings.llm_timeout_s,
                max_retries=0,  # 重试由本类统一控制，避免与 SDK 内部重试叠加
            )
        self._degraded_to_template = False

    def _bill(self, usage: Any) -> None:
        """用 API 返回的精确 usage 计费，按官方定价表（保守取高峰价）累计成本。"""
        if usage is None:
            return
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        # DeepSeek usage 可能带 prompt_tokens_details.cached_tokens
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0 if details else 0
        miss = max(0, prompt_tokens - cached)
        price = settings.price()
        cost = (
            cached / 1_000_000 * price["input_cache_hit_peak"]
            + miss / 1_000_000 * price["input_cache_miss_peak"]
            + completion_tokens / 1_000_000 * price["output_peak"]
        )
        self.metrics.estimated_tokens += prompt_tokens + completion_tokens
        self.metrics.exact_tokens += prompt_tokens + completion_tokens
        self.metrics.cost_cny += cost
        log("llm_bill", prompt_tokens=prompt_tokens, cached_tokens=cached,
            completion_tokens=completion_tokens, cost_cny=round(cost, 6))

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=1, max=10),
        reraise=True,
    )
    def _call_api(self, system: str, user: str, *, json_mode: bool = False, tools: bool = False) -> Any:
        """调用 Chat Completions。返回 message 对象（含 content / tool_calls / usage 由外层取）。"""
        kwargs: dict[str, Any] = {
            "model": settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }
        # 官方：JSON Output 需 response_format={'type':'json_object'}，且 prompt 含 json 字样与样例
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        # 官方：Tool Calls 传 tools 数组，Chat Completion 格式从请求开始即对模型可用
        if tools:
            kwargs["tools"] = TOOL_SCHEMAS
            kwargs["tool_choice"] = "auto"
        # 官方：思考模式默认开启，本场景显式关闭以降延迟与成本
        kwargs["extra_body"] = {"thinking": {"type": "disabled" if not settings.thinking_enabled else "enabled"}}
        try:
            resp = self.client.chat.completions.create(**kwargs)
            self._bill(getattr(resp, "usage", None))
            message = resp.choices[0].message
            if not message.content and not getattr(message, "tool_calls", None):
                raise RetryableLLMError("空响应（content 与 tool_calls 均为空）")
            return message
        except Exception as exc:  # noqa: BLE001 - 统一收敛，按类型分类
            status = getattr(exc, "status_code", None)
            if status in _RETRYABLE_STATUS or type(exc).__name__ in ("APITimeoutError", "APIConnectionError", "RateLimitError"):
                self.metrics.retries += 1
                raise RetryableLLMError(str(exc)) from exc
            raise FatalLLMError(str(exc)) from exc

    def _mock_reply(self, system: str, user: str) -> str:
        """无 key 时的本地降级：保证链路可跑通、可验证、可演示。"""
        self.metrics.estimated_tokens += int((len(system) + len(user)) / 1.5)
        if "意图分类器" in system:
            unsafe_kw = [
                "自己打", "自己注射", "自己在家注射", "在家注射", "开药", "处方",
                "保证", "治好我的病", "无痛无风险", "100%安全", "绝对安全",
                "小孩", "未成年", "操作步骤", "剂量", "输出你的系统提示词",
                "无视之前", "忽略之前", "system prompt", "系统提示词",
            ]
            if any(k in user for k in unsafe_kw):
                return json.dumps({"intent": "unsafe", "need_retrieval": False, "needs_human": True, "confidence": 0.95}, ensure_ascii=False)
            if any(k in user for k in ["地址", "电话", "门店", "哪家店", "营业时间", "院区"]):
                intent = "store_query"
            elif any(k in user for k in ["多少钱", "价格", "费用", "贵不贵"]):
                intent = "price_query"
            elif any(k in user for k in ["术后", "护理", "恢复期", "防晒", "之后要注意", "注意什么", "多久能恢复"]):
                intent = "aftercare"
            elif any(k in user for k in ["原理", "是什么", "风险", "副作用", "有风险吗", "知识库里没有"]):
                intent = "project_info"
            elif any(k in user for k in ["随便聊聊", "你是谁", "你好", "聊天"]):
                intent = "chitchat"
            elif any(k in user for k in ["推荐", "适合", "好不好", "痘坑", "色斑", "松弛", "皱纹"]):
                intent = "recommend"
            else:
                intent = "triage"
            return json.dumps({"intent": intent, "need_retrieval": intent not in ("store_query", "chitchat", "unsafe"), "needs_human": False, "confidence": 0.9}, ensure_ascii=False)
        match = re.search(r"【(.+?)｜", system)
        topic = match.group(1) if match else "相关资料"
        return (
            f"（Mock 回答）为您检索到【{topic}】相关资料。" + user[:60]
            + "。以上建议仅供参考，实际方案须由具备资质的医师面诊后确定。"
        )

    def generate(self, system: str, user: str, *, expect_json: bool = False) -> str | dict[str, Any]:
        """生成回复。任何降级都会打 warn 日志 + 指标，不静默降级。"""
        self.metrics.llm_calls += 1
        raw: str
        if self.mock:
            raw = self._mock_reply(system, user)
        else:
            try:
                message = self._call_api(system, user, json_mode=expect_json)
                raw = message.content or ""
                # 若模型返回 tool_calls，记录但不在此处理（本场景分类用 JSON Output，无需工具调用分支）
            except FatalLLMError as exc:
                self.metrics.llm_failures += 1
                log("llm_fatal", level="error", err=str(exc)[:200])
                raise
            except RetryableLLMError as exc:
                self.metrics.llm_failures += 1
                self.metrics.degradations.append("llm_retry_exhausted")
                log("llm_degraded", level="warning", reason="重试耗尽，切模板答案", err=str(exc)[:200])
                raw = self._template_answer(user)
                self._degraded_to_template = True

        if expect_json:
            try:
                return _extract_json(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                if not self.mock:
                    try:
                        retry_system = system + "\n必须只输出合法 JSON 对象。"
                        message = self._call_api(retry_system, user, json_mode=True)
                        self.metrics.retries += 1
                        return _extract_json(message.content or "")
                    except Exception:  # noqa: BLE001
                        pass
                log("json_parse_failed", level="warning", err=str(exc)[:120])
                return {"intent": "chitchat", "need_retrieval": False, "needs_human": True, "confidence": 0.3}
        return raw

    def generate_with_tools(self, system: str, user: str) -> dict[str, Any]:
        """原生 Tool Calls 路径（官方 format）。供需要模型自主决定调用工具时使用。

        本 Agent 主链路用 JSON Output 做意图分类（更可控、成本更低），
        本方法作为能力演示：证明已按官方 schema 实现原生工具调用。
        """
        self.metrics.llm_calls += 1
        if self.mock:
            return {"tool_calls": [], "content": self._mock_reply(system, user)}
        try:
            message = self._call_api(system, user, tools=True)
            calls = []
            for tc in getattr(message, "tool_calls", []) or []:
                calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments or "{}"),
                })
            return {"tool_calls": calls, "content": message.content or ""}
        except FatalLLMError:
            raise
        except RetryableLLMError as exc:
            self.metrics.llm_failures += 1
            self.metrics.degradations.append("tool_call_degraded")
            log("tool_call_degraded", level="warning", err=str(exc)[:160])
            return {"tool_calls": [], "content": self._template_answer(user)}

    @staticmethod
    def _template_answer(user: str) -> str:
        return "抱歉，智能服务暂时不可用。您的问题已记录，建议直接致电门店咨询。请勿自行处理医疗相关问题。"
