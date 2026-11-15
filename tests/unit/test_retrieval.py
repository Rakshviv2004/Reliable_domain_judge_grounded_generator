from __future__ import annotations

import numpy as np

from retrieval.bm25 import BM25Index
from retrieval.config import RetrievalConfig
from retrieval.embeddings import HashingEmbedder
from retrieval.fusion import rrf
from retrieval.reranker import OverlapReranker
from retrieval.retriever import HybridRetriever
from retrieval.store import chunk_text_for_index
from retrieval.vector_search import VectorIndex
from tests.helpers import make_chunk

TEXTS = {
    "c1#sec1#p1": "hypertension blood pressure target adults",
    "c2#sec1#p1": "asthma inhaler dose adults",
    "c3#sec1#p1": "kidney disease dialysis monitoring",
    "c4#sec1#p1": "thyroid hormone replacement",
}


def _retriever() -> HybridRetriever:
    chunks = [make_chunk(cid, text) for cid, text in TEXTS.items()]
    embedder = HashingEmbedder(dim=512)
    vectors = embedder.embed_documents([chunk_text_for_index(c) for c in chunks])
    return HybridRetriever(chunks, vectors, embedder, OverlapReranker(), RetrievalConfig())


def test_rrf_is_deterministic_and_rewards_agreement() -> None:
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert [i for i, _ in fused][:2] == ["a", "b"]
    assert fused == rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)


def test_bm25_finds_the_matching_chunk() -> None:
    index = BM25Index(list(TEXTS), list(TEXTS.values()))
    assert index.search("asthma inhaler", 2)[0][0] == "c2#sec1#p1"
    assert index.search("", 2) == []


def test_vector_index_returns_nearest_chunk() -> None:
    embedder = HashingEmbedder(dim=512)
    ids = list(TEXTS)
    index = VectorIndex(ids, embedder.embed_documents(list(TEXTS.values())))
    assert index.search(embedder.embed_query("asthma inhaler dose"), 2)[0][0] == "c2#sec1#p1"


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    e = HashingEmbedder(dim=64)
    a, b = e.embed_query("same words here"), e.embed_query("same words here")
    assert np.array_equal(a, b)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5


def test_every_mode_ranks_the_right_chunk_first() -> None:
    r = _retriever()
    for mode in r.available_modes():
        assert r.retrieve("asthma inhaler dose", mode=mode).hits[0].chunk_id == "c2#sec1#p1", mode


def test_top_k_and_scores_are_respected() -> None:
    result = _retriever().retrieve("blood pressure", top_k=2)
    assert len(result.hits) == 2
    assert result.top_score == result.hits[0].score
