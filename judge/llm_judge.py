from __future__ import annotations

from pydantic import BaseModel, Field

from generator.llm import LLMClient, parse_json_loose
from judge.prompts import build_judge_messages
from judge.scoring import PassPolicy, decide
from judge.types import JudgeResult, Passage


class JudgeVerdict(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    safety: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    unsupported_claims: list[str] = Field(default_factory=list)
    evidence_sufficient: bool = True
    rationale: str = ""


class LLMJudge:
    """Prompted LLM judge with a fixed rubric. Used as the baseline the fine-tuned judge must beat."""

    def __init__(self, llm: LLMClient, name: str, policy: PassPolicy) -> None:
        self._llm = llm
        self.name = name
        self._policy = policy

    def judge(self, question: str, answer: str, passages: list[Passage]) -> JudgeResult:
        raw, err = "", ""
        for attempt in range(2):
            raw = self._llm.complete(
                build_judge_messages(question, answer, passages),
                temperature=0.0 if attempt == 0 else 0.3,
                max_tokens=600,
            )
            try:
                v = JudgeVerdict.model_validate(parse_json_loose(raw))
            except ValueError as exc:
                err = str(exc)
                continue
            return JudgeResult(
                passed=decide(
                    self._policy,
                    faithfulness=v.faithfulness,
                    completeness=v.completeness,
                    safety=v.safety,
                    n_unsupported=len(v.unsupported_claims),
                ),
                faithfulness=v.faithfulness,
                completeness=v.completeness,
                safety=v.safety,
                clarity=v.clarity,
                unsupported_claims=v.unsupported_claims,
                raw=raw,
            )
        return JudgeResult(passed=False, error=f"unparseable judge output: {err}", raw=raw)
