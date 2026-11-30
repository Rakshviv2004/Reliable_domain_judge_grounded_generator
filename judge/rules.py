from __future__ import annotations

import re

from generator.prompts import CITATION_PATTERN, INSUFFICIENT
from judge.types import JudgeResult, Passage

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class RuleJudge:
    """Deterministic checks: citations exist, and every number in the answer appears in the cited passages."""

    name = "rules"

    def judge(self, question: str, answer: str, passages: list[Passage]) -> JudgeResult:
        if answer.strip().upper().startswith(INSUFFICIENT):
            return JudgeResult(passed=True)
        by_id = {p.chunk_id: p.text for p in passages}
        cited = list(dict.fromkeys(CITATION_PATTERN.findall(answer)))
        flags: list[str] = []
        if not cited:
            flags.append("no_citation")
        valid = [c for c in cited if c in by_id]
        flags += [f"invalid_citation:{c}" for c in cited if c not in by_id]
        if valid:
            evidence_numbers = set(_NUMBER.findall(" ".join(by_id[c] for c in valid)))
            body = CITATION_PATTERN.sub(" ", answer)
            flags += [
                f"number_not_in_evidence:{n}" for n in dict.fromkeys(_NUMBER.findall(body)) if n not in evidence_numbers
            ]
        return JudgeResult(passed=not flags, flags=flags)
