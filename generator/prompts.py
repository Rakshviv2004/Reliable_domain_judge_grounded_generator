from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from retrieval.retriever import Hit

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.\-/#]+)\]")

SYSTEM_PROMPT = """You answer questions using ONLY the evidence passages provided.

Rules:
1. Every factual statement must end with a citation of the passage it comes from, written as [passage_id], for example [doc-a#sec1#p1].
2. Use only passage ids that appear in the evidence. Never invent ids.
3. If the passages do not contain enough information to answer, reply with INSUFFICIENT_EVIDENCE followed by one sentence saying what is missing.
4. Do not add outside knowledge, advice or caveats that are not in the passages.
5. Be concise and direct."""


def format_evidence(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk_id}]\n{h.text}" for h in hits)


def build_messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    user = f"EVIDENCE:\n{format_evidence(hits)}\n\nQUESTION:\n{question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
