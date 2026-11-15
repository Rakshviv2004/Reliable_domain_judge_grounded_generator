from __future__ import annotations

from typing import Protocol

from retrieval.bm25 import tokenize


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]


class OverlapReranker:
    """Token-overlap scorer for tests and offline plumbing runs. Not a real model."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / (len(q) or 1) for p in passages]


def make_reranker(model: str) -> Reranker:
    if model == "overlap":
        return OverlapReranker()
    return CrossEncoderReranker(model)
