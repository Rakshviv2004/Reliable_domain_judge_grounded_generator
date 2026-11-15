from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class EmbedderConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    batch_size: int = 32


class RerankerConfig(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class SearchConfig(BaseModel):
    top_k_dense: int = 30
    top_k_bm25: int = 30
    rrf_k: int = 60
    rerank_pool: int = 20
    top_k_final: int = 6


class RetrievalConfig(BaseModel):
    chunks_file: Path = Path("data/processed/chunks.jsonl")
    index_dir: Path = Path("data/index")
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    min_score: float | None = None


def load_yaml(path: str | Path = "configs/phase1.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return dict(data)


def load_retrieval_config(path: str | Path = "configs/phase1.yaml") -> RetrievalConfig:
    return RetrievalConfig(**load_yaml(path).get("retrieval", {}))
