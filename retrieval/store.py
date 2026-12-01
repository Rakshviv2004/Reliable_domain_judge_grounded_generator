from __future__ import annotations

from pathlib import Path

from ingestion.schemas import Chunk


def load_chunks(path: Path) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Chunk.model_validate_json(line) for line in lines if line.strip()]


def chunk_text_for_index(chunk: Chunk) -> str:
    """Text that is embedded and BM25-indexed: heading plus body."""
    return f"{chunk.heading}\n{chunk.text}"
