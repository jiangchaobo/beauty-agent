"""向量知识库：ChromaDB + 本地哈希 embedding（离线可用，无模型下载依赖）。

选择本地哈希 embedding 而非在线 embedding 模型的原因：
1. 零网络依赖，代码在任意环境可直接跑通验证；
2. 确定性输出，便于评测集回归比对；
3. 演示场景足够。生产环境应替换为真实语义 embedding 模型 [选型需查官方文档与基准]。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

# 关闭 Chroma 匿名遥测：避免离线/受限环境下的报错噪音，也避免数据外发
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from chromadb.config import Settings

DIM = 256


class HashEmbeddingFunction(EmbeddingFunction):
    """字符 bigram 哈希向量。确定性、离线、无需下载模型。"""

    def __call__(self, input: Documents) -> Embeddings:  # noqa: N802 - 匹配 Chroma 接口签名
        vectors: list[list[float]] = []
        for text in input:
            vec = [0.0] * DIM
            normalized = "".join(ch for ch in text.lower() if not ch.isspace())
            grams = [normalized[i : i + 2] for i in range(len(normalized) - 1)] or [normalized]
            for gram in grams:
                digest = hashlib.md5(gram.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % DIM
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class KnowledgeStore:
    def __init__(self, knowledge_path: str, top_k: int = 3) -> None:
        self.top_k = top_k
        self._client = chromadb.EphemeralClient(
            settings=Settings(anonymized_telemetry=False)
        )
        self._collection = self._client.create_collection(
            name="medical_beauty_kb",
            embedding_function=HashEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
        self._docs: dict[str, dict[str, Any]] = {}
        self._load(Path(knowledge_path))

    def _load(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            self._docs[item["id"]] = item
        self._collection.add(
            ids=[item["id"] for item in items],
            documents=[item["title"] + " " + item["content"] + " " + " ".join(item["suitable"]) for item in items],
            metadatas=[
                {"title": item["title"], "category": item["category"], "risk_level": item["risk_level"]}
                for item in items
            ],
        )

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        k = min(top_k or self.top_k, len(self._docs))
        if k <= 0:
            return []
        result = self._collection.query(query_texts=[query], n_results=k)
        ids = result["ids"][0] if result and result.get("ids") else []
        return [self._docs[i] for i in ids if i in self._docs]

    @staticmethod
    def format_context(items: list[dict[str, Any]]) -> str:
        if not items:
            return "（知识库无相关内容）"
        blocks = []
        for item in items:
            blocks.append(
                f"【{item['title']}｜{item['category']}｜风险等级:{item['risk_level']}】\n"
                f"{item['content']}\n参考价格：{item['reference_price']}"
            )
        return "\n---\n".join(blocks)
