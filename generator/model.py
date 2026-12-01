from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from generator.llm import LLMClient
from generator.prompts import CITATION_PATTERN, INSUFFICIENT, build_messages
from retrieval.retriever import Hit, HybridRetriever


class Answer(BaseModel):
    question: str
    text: str
    status: Literal["answered", "insufficient_evidence"]
    citations: list[str]  # cited ids that exist in the evidence, in order, unique
    invalid_citations: list[str]  # cited ids that were not in the evidence (fabricated)
    top_score: float | None
    evidence: list[Hit]


class GroundedGenerator:
    """Baseline generator: retrieve, apply the evidence gate, then answer with citations."""

    def __init__(
        self,
        llm: LLMClient,
        retriever: HybridRetriever,
        *,
        min_score: float | None = None,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._min_score = min_score
        self._temperature = temperature
        self._max_tokens = max_tokens

    def answer(self, question: str) -> Answer:
        result = self._retriever.retrieve(question)
        top = result.top_score
        gated = top is None or (self._min_score is not None and top < self._min_score)
        if gated:
            text = f"{INSUFFICIENT}: the retrieved passages do not contain enough information to answer this question."
            return Answer(
                question=question,
                text=text,
                status="insufficient_evidence",
                citations=[],
                invalid_citations=[],
                top_score=top,
                evidence=result.hits,
            )

        text = self._llm.complete(
            build_messages(question, result.hits), temperature=self._temperature, max_tokens=self._max_tokens
        ).strip()
        evidence_ids = {h.chunk_id for h in result.hits}
        cited = list(dict.fromkeys(CITATION_PATTERN.findall(text)))
        status: Literal["answered", "insufficient_evidence"] = (
            "insufficient_evidence" if text.upper().startswith(INSUFFICIENT) else "answered"
        )
        return Answer(
            question=question,
            text=text,
            status=status,
            citations=[c for c in cited if c in evidence_ids],
            invalid_citations=[c for c in cited if c not in evidence_ids],
            top_score=top,
            evidence=result.hits,
        )
