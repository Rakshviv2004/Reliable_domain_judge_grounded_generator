from __future__ import annotations

import json
from typing import Literal

import numpy as np
from pydantic import BaseModel

from ingestion.schemas import Chunk
from retrieval.bm25 import BM25Index
from retrieval.config import RetrievalConfig
from retrieval.embeddings import Embedder, Vectors, make_embedder
from retrieval.fusion import rrf
from retrieval.reranker import Reranker, make_reranker
from retrieval.store import chunk_text_for_index, load_chunks
from retrieval.vector_search import VectorIndex

Mode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    heading: str
    text: str
    score: float


class RetrievalResult(BaseModel):
    query: str
    hits: list[Hit]

    @property
    def top_score(self) -> float | None:
        return self.hits[0].score if self.hits else None


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: Vectors,
        embedder: Embedder,
        reranker: Reranker | None,
        cfg: RetrievalConfig,
    ) -> None:
        self._cfg = cfg
        self._chunks = {c.chunk_id: c for c in chunks}
        ids = [c.chunk_id for c in chunks]
        self._bm25 = BM25Index(ids, [chunk_text_for_index(c) for c in chunks])
        self._vec = VectorIndex(ids, vectors)
        self._embedder = embedder
        self._reranker = reranker

    @classmethod
    def from_artifacts(
        cls,
        cfg: RetrievalConfig,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> HybridRetriever:
        chunks = load_chunks(cfg.chunks_file)
        ids = json.loads((cfg.index_dir / "chunk_ids.json").read_text(encoding="utf-8"))
        meta = json.loads((cfg.index_dir / "index_meta.json").read_text(encoding="utf-8"))
        if ids != [c.chunk_id for c in chunks]:
            raise ValueError("Index does not match chunks.jsonl. Rebuild it with: make index")
        if meta["model"] != cfg.embedder.model:
            raise ValueError(
                f"Index was built with {meta['model']} but the config says {cfg.embedder.model}. Run: make index"
            )
        vectors = np.load(cfg.index_dir / "embeddings.npy")
        embedder = embedder or make_embedder(cfg.embedder.model, cfg.embedder.query_prefix, cfg.embedder.batch_size)
        if reranker is None and cfg.reranker.enabled:
            reranker = make_reranker(cfg.reranker.model)
        return cls(chunks, vectors, embedder, reranker, cfg)

    @property
    def default_mode(self) -> Mode:
        return "hybrid_rerank" if self._reranker is not None else "hybrid"

    def available_modes(self) -> list[Mode]:
        if self._reranker is not None:
            return list(MODES)
        return [m for m in MODES if m != "hybrid_rerank"]

    def _hit(self, chunk_id: str, score: float) -> Hit:
        c = self._chunks[chunk_id]
        return Hit(chunk_id=chunk_id, doc_id=c.doc_id, heading=c.heading, text=c.text, score=float(score))

    def retrieve(self, query: str, *, top_k: int | None = None, mode: Mode | None = None) -> RetrievalResult:
        s = self._cfg.search
        mode = mode or self.default_mode
        k = top_k or s.top_k_final
        sparse = self._bm25.search(query, s.top_k_bm25) if mode != "dense" else []
        dense = self._vec.search(self._embedder.embed_query(query), s.top_k_dense) if mode != "bm25" else []

        ranked: list[tuple[str, float]]
        if mode == "bm25":
            ranked = sparse[:k]
        elif mode == "dense":
            ranked = dense[:k]
        else:
            fused = rrf([[i for i, _ in dense], [i for i, _ in sparse]], s.rrf_k)
            if mode == "hybrid_rerank" and self._reranker is not None:
                pool = [i for i, _ in fused[: max(s.rerank_pool, k)]]
                scores = self._reranker.score(query, [chunk_text_for_index(self._chunks[i]) for i in pool])
                ranked = sorted(zip(pool, scores, strict=True), key=lambda t: (-t[1], t[0]))[:k]
            else:
                ranked = fused[:k]
        return RetrievalResult(query=query, hits=[self._hit(i, sc) for i, sc in ranked])
