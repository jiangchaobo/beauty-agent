"""CLI 入口：单轮问答 + 交互模式。运行命令见 README。"""
from __future__ import annotations

import argparse
import json
import sys

from app.agent import BeautyAgent
from config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="医美智能咨询助手（Routing + RAG 有界 Agent）")
    parser.add_argument("-q", "--query", help="单轮提问；不传则进入交互模式")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出完整结果（含 trace 与指标）")
    args = parser.parse_args()

    agent = BeautyAgent()

    if args.query:
        result = agent.run(args.query)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"\n[意图] {result.intent}  [trace] {result.trace_id}\n")
            print(result.answer)
            if result.needs_human:
                print("\n[提示] 本轮已转人工处理。")
        return

    mode = "Mock（未配置 API key）" if settings.mock_mode else f"真实模型 {settings.model}"
    print(f"医美智能咨询助手已启动｜模式：{mode}")
    print("输入问题回车发送，输入 quit 退出。\n")
    while True:
        try:
            query = input("你：").strip()
        except EOFError:
            break
        if query.lower() in ("quit", "exit", "q"):
            print("已退出。")
            break
        result = agent.run(query)
        print(f"\n助手：{result.answer}")
        print(f"（意图 {result.intent}｜trace {result.trace_id}｜耗时 {result.metrics['latency_ms']}ms）\n")


if __name__ == "__main__":
    main()
