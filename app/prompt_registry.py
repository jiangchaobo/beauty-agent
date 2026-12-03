"""Prompt 版本化管理：从磁盘加载指定版本，支持按版本号回滚而不改代码。"""
from __future__ import annotations

import json
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class PromptRegistry:
    def __init__(self, base_dir: Path = PROMPTS_DIR) -> None:
        self.base_dir = base_dir

    def current_version(self, name: str) -> str:
        meta_path = self.base_dir / name / "meta.json"
        with meta_path.open("r", encoding="utf-8") as f:
            return json.load(f)["current"]

    def load(self, name: str, version: str | None = None) -> str:
        ver = version or self.current_version(name)
        path = self.base_dir / name / f"{ver}.md"
        if not path.exists():
            raise FileNotFoundError(f"Prompt 版本不存在: {path}")
        return path.read_text(encoding="utf-8")

    def render(self, name: str, version: str | None = None, **kwargs: str) -> str:
        template = self.load(name, version)
        for key, value in kwargs.items():
            template = template.replace("{" + key + "}", value)
        return template


prompt_registry = PromptRegistry()
