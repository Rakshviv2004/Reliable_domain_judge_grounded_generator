from __future__ import annotations

from ingestion.schemas import Chunk


def make_chunk(chunk_id: str, text: str, doc_id: str | None = None, split: str = "train") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id or chunk_id.split("#")[0],
        section_id="sec1",
        heading="Body",
        text=text,
        n_words=len(text.split()),
        split=split,
        license="public-domain",
        source="test",
    )
