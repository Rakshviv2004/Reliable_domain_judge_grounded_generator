from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]
_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> Vectors: ...

    def embed_query(self, text: str) -> Vectors: ...


class SentenceTransformerEmbedder:
    def __init__(self, model: str, query_prefix: str = "", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self._prefix = query_prefix
        self._batch = batch_size
        # Newer sentence-transformers renamed this method; support both names.
        get_dim = getattr(self._model, "get_embedding_dimension", None)
        if get_dim is None:
            get_dim = self._model.get_sentence_embedding_dimension
        self._dim = int(get_dim() or 0)

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> Vectors:
        out = self._model.encode(
            texts,
            batch_size=self._batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        )
        return np.asarray(out, dtype=np.float32)

    def embed_query(self, text: str) -> Vectors:
        out = self._model.encode([self._prefix + text], normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(out[0], dtype=np.float32)


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests and offline plumbing runs. Not a real model."""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> Vectors:
        v = np.zeros(self._dim, dtype=np.float32)
        for token in _TOKEN.findall(text.lower()):
            bucket = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % self._dim
            v[bucket] += 1.0
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> Vectors:
        return np.stack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> Vectors:
        return self._vec(text)


def make_embedder(model: str, query_prefix: str = "", batch_size: int = 32) -> Embedder:
    """Names like 'hashing-512' give the offline test embedder; anything else is a sentence-transformers model."""
    if model.startswith("hashing-"):
        return HashingEmbedder(dim=int(model.split("-", 1)[1]))
    return SentenceTransformerEmbedder(model, query_prefix, batch_size)
