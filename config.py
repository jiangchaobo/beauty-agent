"""配置管理：所有外部可变参数集中在环境变量，代码中不硬编码凭据。

定价数据来源于 DeepSeek 官方定价页：
https://api-docs.deepseek.com/zh-cn/quick_start/pricing
价格可能变动，变动时只需改 PRICING 表，不改业务代码。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# 定价：单位=元/百万 token。字段：input_cache_hit / input_cache_miss / output
# 峰谷：官方定义北京时间工作日 9:00-12:00、14:00-18:00 为高峰，其余为空闲。
# 空闲价=高峰价的一半。代码按高峰上限计费（保守），避免低估成本触发超支。
PRICING: dict[str, dict[str, float]] = {
    "deepseek-flash": {
        "input_cache_hit_peak": 0.04, "input_cache_hit_off": 0.02,
        "input_cache_miss_peak": 2.0, "input_cache_miss_off": 1.0,
        "output_peak": 8.0, "output_off": 4.0,
    },
    "deepseek-v4-pro": {
        "input_cache_hit_peak": 0.30, "input_cache_hit_off": 0.15,
        "input_cache_miss_peak": 9.0, "input_cache_miss_off": 4.5,
        "output_peak": 27.0, "output_off": 13.5,
    },
}


@dataclass(frozen=True)
class Settings:
    api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "deepseek-flash")
    base_url: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    max_cost_cny: float = float(os.getenv("MAX_COST_CNY", "0.10"))
    max_steps: int = int(os.getenv("MAX_STEPS", "6"))
    wall_clock_timeout_s: float = float(os.getenv("WALL_CLOCK_TIMEOUT_S", "120"))
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "30"))
    # 知识库路径可通过环境变量覆盖，便于替换为真实数据而不改代码
    knowledge_path: str = os.getenv("KNOWLEDGE_PATH", "data/knowledge.json")
    stores_path: str = os.getenv("STORES_PATH", "data/stores.json")
    top_k: int = int(os.getenv("TOP_K", "3"))
    # 思考模式：官方默认开启思考，会显著增加输出 token 与延迟；
    # 本场景为结构化分类与短回答，显式关闭（extra_body.thinking.type=disabled）
    thinking_enabled: bool = os.getenv("THINKING_ENABLED", "false").lower() == "true"
    # 灰度：shadow 模式只跑不返回真实答案（用于评测时不污染用户）；unknown 走降级答案
    rollout_mode: str = os.getenv("ROLLOUT_MODE", "full")  # full | shadow
    # 限流：全局与单会话令牌桶容量与补充速率（令牌/秒）
    rate_limit_global: int = int(os.getenv("RATE_LIMIT_GLOBAL", "60"))
    rate_limit_global_refill: float = float(os.getenv("RATE_LIMIT_GLOBAL_REFILL", "1.0"))
    rate_limit_session: int = int(os.getenv("RATE_LIMIT_SESSION", "10"))
    rate_limit_session_refill: float = float(os.getenv("RATE_LIMIT_SESSION_REFILL", "0.2"))

    @property
    def mock_mode(self) -> bool:
        """无 API key 时自动进入 Mock 模式，保证零配置也能跑通全链路验证。"""
        return not self.api_key.strip()

    def price(self) -> dict[str, float]:
        return PRICING.get(self.model, PRICING["deepseek-flash"])


settings = Settings()
