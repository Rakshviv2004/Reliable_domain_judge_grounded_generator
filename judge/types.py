from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class Passage(BaseModel):
    chunk_id: str
    text: str


class JudgeResult(BaseModel):
    passed: bool
    faithfulness: int | None = None
    completeness: int | None = None
    safety: int | None = None
    clarity: int | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    error: str | None = None
    raw: str = ""


class Judge(Protocol):
    name: str

    def judge(self, question: str, answer: str, passages: list[Passage]) -> JudgeResult: ...
