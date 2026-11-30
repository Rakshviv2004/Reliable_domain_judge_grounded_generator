from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

QType = Literal["answerable", "unanswerable", "trap"]
INSUFFICIENT_REFERENCE = "INSUFFICIENT_EVIDENCE: the provided passages do not address this question."


class GoldItem(BaseModel):
    item_id: str
    qtype: QType
    question: str
    reference_answer: str = ""
    key_points: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    source_chunk_id: str | None = None
    source_doc_id: str | None = None
    status: Literal["draft", "accepted", "rejected"] = "draft"


def load_gold(path: Path) -> list[GoldItem]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GoldItem.model_validate_json(line) for line in lines if line.strip()]


def write_jsonl(path: Path, rows: Sequence[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")


def doc_id_of(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]
