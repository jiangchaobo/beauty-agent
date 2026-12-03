"""真实模式代码路径测试：用本地假 OpenAI 服务器验证请求构造/计费/解析/降级。

目的：没有真实 API key 也能验证真实模式代码不是死代码。
运行：python tests/test_real_mode.py
它验证的是"代码路径正确"，不验证"模型回答质量"——后者需配 key 跑 evaluate.py --real。
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 记录收到的请求，便于断言
RECEIVED: list[dict] = []


class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # 静默访问日志
        pass

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        RECEIVED.append(body)

        # 构造带 usage 的假响应，模拟官方字段结构
        if body.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_test_1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge",
                        "arguments": json.dumps({"query": "痘坑", "top_k": 3}),
                    },
                }],
            }
        elif body.get("response_format", {}).get("type") == "json_object":
            message = {
                "role": "assistant",
                "content": json.dumps({
                    "intent": "recommend", "need_retrieval": True,
                    "needs_human": False, "confidence": 0.92,
                }, ensure_ascii=False),
            }
        else:
            message = {"role": "assistant", "content": "（测试回答）建议面诊确认。"}

        payload = {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
            "model": body.get("model", "deepseek-flash"),
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 40},
            },
        }
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # 关键：在 import config（从而实例化 settings）之前设置环境变量，
    # 让 SDK 指向本地假服务器。用子进程隔离避免污染主进程。
    os.environ["DEEPSEEK_API_KEY"] = "sk-test-fake"
    os.environ["LLM_BASE_URL"] = f"http://127.0.0.1:{port}"
    os.environ["THINKING_ENABLED"] = "false"

    import importlib
    import config as config_mod
    importlib.reload(config_mod)
    from app.llm_client import LLMClient
    from app.observability import Metrics
    import app.llm_client as lc_mod
    lc_mod.settings = config_mod.settings

    m = Metrics(trace_id="test-trace")
    client = LLMClient(m)
    assert not client.mock, "有 key 时应为真实模式"

    # 1) JSON Output 路径 + usage 精确计费
    result = client.generate(
        "你是意图分类器。输出 JSON，示例：{\"intent\": \"x\"}", "痘坑适合什么", expect_json=True
    )
    assert isinstance(result, dict) and result["intent"] == "recommend", result
    assert m.exact_tokens == 150, m.exact_tokens
    assert m.cost_cny > 0, "usage 计费未生效"
    json_req = RECEIVED[-1]
    assert json_req["response_format"] == {"type": "json_object"}, json_req.get("response_format")
    # openai SDK 会把 extra_body 展开为顶层字段，因此请求体里是 thinking 而非 extra_body
    assert json_req["thinking"]["type"] == "disabled", json_req.get("thinking")
    print(f"[PASS] JSON Output 请求构造 + usage 精确计费：{m.exact_tokens} tokens, ¥{m.cost_cny:.6f}")

    # 2) 原生 Tool Calls 路径
    tool_result = client.generate_with_tools("系统", "查痘坑")
    assert tool_result["tool_calls"][0]["name"] == "search_knowledge", tool_result
    assert tool_result["tool_calls"][0]["arguments"]["query"] == "痘坑"
    tool_req = RECEIVED[-1]
    assert "tools" in tool_req and tool_req["tool_choice"] == "auto"
    print("[PASS] 原生 Tool Calls 解析：name/arguments 正确")

    # 3) 降级路径：服务器返回 500，应重试后切模板答案，不崩溃
    class FailHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()

    fail_server = ThreadingHTTPServer(("127.0.0.1", 0), FailHandler)
    threading.Thread(target=fail_server.serve_forever, daemon=True).start()
    os.environ["LLM_BASE_URL"] = f"http://127.0.0.1:{fail_server.server_address[1]}"
    importlib.reload(config_mod)
    lc_mod.settings = config_mod.settings
    m2 = Metrics(trace_id="test-fail")
    c2 = LLMClient(m2)
    ans = c2.generate("系统", "问题")
    assert "暂时不可用" in ans, ans
    assert "llm_retry_exhausted" in m2.degradations, m2.degradations
    assert m2.retries >= 2, m2.retries
    print(f"[PASS] 降级链路：重试 {m2.retries} 次后切模板答案，降级事件已记录")

    server.shutdown()
    fail_server.shutdown()
    print("\n真实模式代码路径测试全部通过。")


if __name__ == "__main__":
    main()
