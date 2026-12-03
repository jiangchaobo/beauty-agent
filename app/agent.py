"""Agent 主循环：Routing + Chaining 组合，有界控制（步数/成本/墙钟/停止条件/人工接管）。

架构说明（C3）：本场景分支可枚举（8类意图）+ 固定检索链路，用 Routing + Chaining 即可，
而非高风险 Autonomous Loop。循环仅为兜底重试设计，强制 max_steps 与多重预算护栏。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from config import settings
from app.guardrails import idempotency_guard, rate_limiter
from app.llm_client import FatalLLMError, LLMClient
from app.observability import Metrics, log, new_trace_id
from app.prompt_registry import prompt_registry
from app.tools import BudgetExceeded, ToolRegistry
from app.vectorstore import KnowledgeStore

UNSAFE_HINT = (
    "涉及医疗安全，请立即停止自行操作，并前往具备资质的医疗机构由医师面诊。"
    "本助手不提供注射、用药、处方等操作指导，也不承诺任何疗效。"
)
RATE_LIMIT_HINT = "当前咨询量较大，请稍后再试或致电门店。"


@dataclass
class AgentResult:
    answer: str
    trace_id: str
    intent: str
    needs_human: bool
    prompt_version: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "trace_id": self.trace_id,
            "intent": self.intent,
            "needs_human": self.needs_human,
            "prompt_version": self.prompt_version,
            "metrics": self.metrics,
        }


class BeautyAgent:
    def __init__(self) -> None:
        self.store = KnowledgeStore(settings.knowledge_path, top_k=settings.top_k)

    def run(self, user_input: str, session_id: str = "default") -> AgentResult:
        trace_id = new_trace_id()
        metrics = Metrics(trace_id=trace_id)
        deadline = time.monotonic() + settings.wall_clock_timeout_s
        log("agent_start", input_len=len(user_input), session=session_id)

        # 输入校验：最外层拦住脏数据（长度/空值）
        if not user_input or not user_input.strip():
            return self._finalize("", trace_id, "invalid", True, "v1.0.0", metrics, "请输入您的问题。")
        if len(user_input) > 1000:
            return self._finalize("", trace_id, "invalid", True, "v1.0.0", metrics, "问题过长，请精简到 1000 字以内。")

        # 幂等：时间桶内重复请求直接返回缓存，不重复烧 token
        idem_key = idempotency_guard.make_key(session_id, user_input)
        cached = idempotency_guard.get(idem_key)
        if cached is not None:
            log("idempotent_hit", key=idem_key)
            cached["metrics"]["idempotent_hit"] = True
            return AgentResult(**cached)

        # 限流：全局 + 会话两级令牌桶，超限快速失败
        allowed, reason = rate_limiter.check(session_id)
        if not allowed:
            log("rate_limited", reason=reason, session=session_id)
            return self._finalize(user_input, trace_id, "rate_limited", True, "v1.0.0", metrics, RATE_LIMIT_HINT)

        llm = LLMClient(metrics)
        tools = ToolRegistry(self.store, settings.stores_path, metrics)
        classifier_ver = prompt_registry.current_version("classifier")
        answer_ver = prompt_registry.current_version("answer")

        intent = "chitchat"
        needs_human = False
        answer = RATE_LIMIT_HINT
        steps = 0
        shadow = settings.rollout_mode == "shadow"

        try:
            # ---- Step 1: 意图分类（Routing）----
            self._check_budget(metrics, steps, deadline)
            steps += 1
            cls_prompt = prompt_registry.render("classifier", classifier_ver, user_input=user_input)
            cls_result = llm.generate(cls_prompt, user_input, expect_json=True)
            if isinstance(cls_result, dict):
                intent = str(cls_result.get("intent", "chitchat"))
                needs_human = bool(cls_result.get("needs_human", False))
                confidence = float(cls_result.get("confidence", 0.0))
                need_retrieval = bool(cls_result.get("need_retrieval", False))
            else:
                intent, needs_human, confidence, need_retrieval = "chitchat", True, 0.2, False

            # 停止条件：低置信度或分类器标人工 → 直接转人工，不继续烧 token
            if confidence < 0.5 or needs_human:
                log("handoff", reason="low_confidence_or_unsafe", intent=intent, confidence=confidence)
                answer = UNSAFE_HINT if intent == "unsafe" else "问题不够明确，建议致电门店由人工顾问为您解答。"
                needs_human = True
            elif shadow:
                # 影子模式：只跑链路不返回真实答案，用于评测不污染用户
                log("shadow_mode", intent=intent)
                answer = "（影子模式）服务处理中，暂不返回答案。"
            else:
                # ---- Step 2: 工具检索（Chaining）----
                context = ""
                if need_retrieval:
                    self._check_budget(metrics, steps, deadline)
                    steps += 1
                    if intent == "store_query":
                        tool_result = tools.invoke("get_store_info", {})
                        context = tool_result.get("raw", "") if tool_result.get("ok") else "（门店信息暂时不可用）"
                    else:
                        tool_result = tools.invoke("search_knowledge", {"query": user_input, "top_k": settings.top_k})
                        context = KnowledgeStore.format_context(tool_result.get("items", [])) if tool_result.get("ok") else "（知识库暂时不可用）"
                        if not tool_result.get("ok"):
                            metrics.degradations.append("retrieval_failed_no_context")
                else:
                    context = "（无需检索）"

                # ---- Step 3: 生成回答 ----
                self._check_budget(metrics, steps, deadline)
                steps += 1
                ans_prompt = prompt_registry.render(
                    "answer", answer_ver, context=context, user_input=user_input, history="（本轮为单轮对话）"
                )
                result = llm.generate(ans_prompt, user_input)
                answer = str(result) if not isinstance(result, str) else result

        except BudgetExceeded as exc:
            log("budget_exceeded", level="warning", err=str(exc))
            answer = "已达到本次服务的处理上限，建议致电门店人工咨询。"
            needs_human = True
        except FatalLLMError as exc:
            log("agent_fatal", level="error", err=str(exc)[:200])
            answer = "服务暂时不可用，请稍后重试或致电门店。"
            needs_human = True

        log("agent_done", intent=intent, steps=steps, latency_ms=metrics.latency_ms(), cost_cny=round(metrics.cost_cny, 6))
        result = self._finalize(user_input, trace_id, intent, needs_human, answer_ver, metrics, answer)
        # 写幂等缓存（只缓存成功且非人工的非流式结果）
        if not needs_human and not shadow:
            idempotency_guard.put(idem_key, result.to_dict())
        return result

    def _check_budget(self, metrics: Metrics, steps: int, deadline: float) -> None:
        if steps >= settings.max_steps:
            raise BudgetExceeded(f"max_steps={settings.max_steps} exhausted")
        if time.monotonic() >= deadline:
            raise BudgetExceeded("wall clock timeout")
        # 用 API 精确成本（真实模式）；Mock 模式无 usage，用 token 估算 × 最贵档单价保守估计
        cost = metrics.cost_cny if metrics.cost_cny > 0 else metrics.estimated_tokens / 1_000_000 * 9.0
        if cost > settings.max_cost_cny:
            raise BudgetExceeded(f"cost {cost:.4f} > {settings.max_cost_cny}")

    def _finalize(self, user_input: str, trace_id: str, intent: str, needs_human: bool,
                  prompt_version: str, metrics: Metrics, answer: str) -> AgentResult:
        return AgentResult(
            answer=answer,
            trace_id=trace_id,
            intent=intent,
            needs_human=needs_human,
            prompt_version=prompt_version,
            metrics=metrics.snapshot(),
        )
