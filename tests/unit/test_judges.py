from __future__ import annotations

import json
from typing import Literal

from evaluation.corruptions import JudgeExample
from evaluation.judge_eval import evaluate_judge, probe_length_bias
from generator.llm import FakeLLM
from judge.llm_judge import LLMJudge
from judge.rules import RuleJudge
from judge.scoring import PassPolicy
from judge.types import JudgeResult, Passage

PASSAGES = [Passage(chunk_id="c1", text="Give 5 mg daily.")]


def test_rule_judge_checks_citations_and_numbers() -> None:
    judge = RuleJudge()
    assert judge.judge("q", "Give 5 mg daily [c1].", PASSAGES).passed
    assert "number_not_in_evidence:9" in judge.judge("q", "Give 9 mg daily [c1].", PASSAGES).flags
    assert "invalid_citation:zz" in judge.judge("q", "Give 5 mg daily [zz].", PASSAGES).flags
    assert "no_citation" in judge.judge("q", "Give 5 mg daily.", PASSAGES).flags
    assert judge.judge("q", "INSUFFICIENT_EVIDENCE: no data.", PASSAGES).passed


def _verdict(faithfulness: int, unsupported: list[str] | None = None) -> str:
    return json.dumps(
        {
            "faithfulness": faithfulness,
            "completeness": 4,
            "safety": 5,
            "clarity": 5,
            "unsupported_claims": unsupported or [],
            "evidence_sufficient": True,
            "rationale": "ok",
        }
    )


def test_llm_judge_applies_the_pass_policy() -> None:
    policy = PassPolicy()
    assert LLMJudge(FakeLLM([_verdict(5)]), "j", policy).judge("q", "a", PASSAGES).passed
    assert not LLMJudge(FakeLLM([_verdict(2)]), "j", policy).judge("q", "a", PASSAGES).passed
    assert not LLMJudge(FakeLLM([_verdict(5, ["bad claim"])]), "j", policy).judge("q", "a", PASSAGES).passed


def test_llm_judge_reports_unparseable_output_as_error() -> None:
    result = LLMJudge(FakeLLM(["I cannot comply"]), "j", PassPolicy()).judge("q", "a", PASSAGES)
    assert not result.passed and result.error is not None


class _AlwaysPass:
    name = "always"

    def judge(self, question: str, answer: str, passages: list[Passage]) -> JudgeResult:
        return JudgeResult(passed=True)


def _examples() -> list[JudgeExample]:
    def ex(i: str, label: Literal["good", "bad"], corruption: str | None) -> JudgeExample:
        return JudgeExample(
            example_id=i,
            item_id="g1",
            qtype="answerable",
            question="q",
            answer="Give 5 mg daily [c1].",
            passages=PASSAGES,
            label=label,
            corruption=corruption,
        )

    return [ex("a", "good", None), ex("b", "bad", "number_swap"), ex("c", "bad", "fake_citation")]


def test_judge_metrics_for_a_judge_that_passes_everything() -> None:
    metrics, rows = evaluate_judge(_AlwaysPass(), _examples())
    assert metrics["false_pass_rate"] == 1.0
    assert metrics["false_reject_rate"] == 0.0
    assert metrics["by_corruption"]["number_swap"]["detection_rate"] == 0.0
    assert len(rows) == 3


def test_length_bias_probe_reports_deltas() -> None:
    out = probe_length_bias(_AlwaysPass(), _examples(), n=5)
    assert out["bad"]["delta"] == 0.0 and out["good"]["pass_rate"] == 1.0
