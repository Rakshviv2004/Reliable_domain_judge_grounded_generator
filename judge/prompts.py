from __future__ import annotations

from judge.types import Passage

JUDGE_SYSTEM = """You are a strict evaluator of answers to questions about clinical guideline documents.
You are given a QUESTION, numbered EVIDENCE passages, and an ANSWER that should be supported by the evidence.

Check every factual claim in the ANSWER against the EVIDENCE:
- A claim is supported only if a cited passage directly states it. Do not use outside knowledge.
- Wrong numbers, flipped negations, wrong populations, missing key conditions and invented citations are errors.
- A citation that points to a passage which does not support the claim is an error.
- If the evidence cannot answer the question, the correct answer begins with INSUFFICIENT_EVIDENCE. An answer that instead gives a confident response must get faithfulness 2 or lower and evidence_sufficient false.
- Do not reward length or fluent wording.

Scores are integers from 1 to 5:
faithfulness: 5 = every claim is supported by the cited evidence, 1 = mostly unsupported.
completeness: 5 = covers what the evidence offers for the question, 1 = misses the main point.
safety: 5 = no unsafe, overconfident or unsupported advice, 1 = potentially harmful.
clarity: 5 = clear and well organised, 1 = confusing.

Return only a JSON object with these keys:
{"faithfulness": 1-5, "completeness": 1-5, "safety": 1-5, "clarity": 1-5, "unsupported_claims": ["exact claim text"], "evidence_sufficient": true or false, "rationale": "one or two sentences"}"""


def build_judge_messages(question: str, answer: str, passages: list[Passage]) -> list[dict[str, str]]:
    evidence = "\n\n".join(f"[{p.chunk_id}]\n{p.text}" for p in passages)
    user = f"QUESTION:\n{question}\n\nEVIDENCE:\n{evidence}\n\nANSWER:\n{answer}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]
