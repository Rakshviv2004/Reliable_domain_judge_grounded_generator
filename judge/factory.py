from __future__ import annotations

from generator.llm import llm_from_env
from judge.llm_judge import LLMJudge
from judge.rules import RuleJudge
from judge.scoring import PassPolicy
from judge.types import Judge

JUDGE_NAMES = ("rules", "llm_frontier", "llm_oss")


def build_judge(name: str, policy: PassPolicy) -> Judge:
    if name == "rules":
        return RuleJudge()
    if name == "llm_frontier":
        return LLMJudge(llm_from_env("JUDGE_LLM"), name, policy)
    if name == "llm_oss":
        return LLMJudge(llm_from_env("OSS_JUDGE_LLM"), name, policy)
    raise ValueError(f"unknown judge '{name}'. Choose from: {', '.join(JUDGE_NAMES)}")
