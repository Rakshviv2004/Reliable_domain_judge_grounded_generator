from __future__ import annotations

from qdrant_client import QdrantClient, models

from retrieval.embeddings import Vectors


class VectorIndex:
    """Dense search backed by Qdrant in in-memory mode. Swap QdrantClient(url=...) for a server in Phase 4."""

    COLLECTION = "chunks"

    def __init__(self, ids: list[str], vectors: Vectors) -> None:
        self._ids = ids
        self._client = QdrantClient(":memory:")
        self._client.create_collection(
            collection_name=self.COLLECTION,
            vectors_config=models.VectorParams(size=int(vectors.shape[1]), distance=models.Distance.COSINE),
        )
        self._client.upload_collection(
            collection_name=self.COLLECTION,
            vectors=vectors,
            ids=list(range(len(ids))),
        )

    def search(self, query_vector: Vectors, k: int) -> list[tuple[str, float]]:
        result = self._client.query_points(collection_name=self.COLLECTION, query=query_vector.tolist(), limit=k)
        return [(self._ids[int(p.id)], float(p.score)) for p in result.points]
