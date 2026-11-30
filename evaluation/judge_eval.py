from __future__ import annotations

import random
import statistics
from time import perf_counter
from typing import Any

from evaluation.agreement import cohen_kappa
from evaluation.corruptions import JudgeExample
from judge.types import Judge, JudgeResult

PAD = (
    " In summary, this is an important consideration for both clinicians and patients, "
    "and it should be reviewed carefully in routine practice."
)


def _run(judge: Judge, ex: JudgeExample, answer: str | None = None) -> tuple[JudgeResult, float]:
    start = perf_counter()
    try:
        result = judge.judge(ex.question, answer if answer is not None else ex.answer, ex.passages)
    except Exception as exc:  # a failing call must not abort the whole run
        result = JudgeResult(passed=False, error=f"{type(exc).__name__}: {exc}")
    return result, perf_counter() - start


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize_judge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if not r["error"]]
    bad = [r for r in valid if r["label"] == "bad"]
    good = [r for r in valid if r["label"] == "good"]
    by_corruption: dict[str, Any] = {}
    for name in sorted({r["corruption"] for r in bad}):
        group = [r for r in bad if r["corruption"] == name]
        by_corruption[name] = {"n": len(group), "detection_rate": _rate([not r["passed"] for r in group])}
    seconds = [r["seconds"] for r in rows]
    kappa = None
    if valid:
        kappa = round(cohen_kappa(["good" if r["passed"] else "bad" for r in valid], [r["label"] for r in valid]), 4)
    return {
        "n_examples": len(rows),
        "error_rate": _rate([bool(r["error"]) for r in rows]),
        "false_pass_rate": _rate([r["passed"] for r in bad]),
        "false_reject_rate": _rate([not r["passed"] for r in good]),
        "bad_detection_rate": _rate([not r["passed"] for r in bad]),
        "kappa_vs_labels": kappa,
        "by_corruption": by_corruption,
        "mean_seconds": round(statistics.fmean(seconds), 3) if seconds else None,
        "p95_seconds": round(sorted(seconds)[int(0.95 * (len(seconds) - 1))], 3) if seconds else None,
    }


def evaluate_judge(judge: Judge, examples: list[JudgeExample]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for n, ex in enumerate(examples, start=1):
        print(f"  {judge.name}: {n}/{len(examples)}", end="\r", flush=True)
        result, seconds = _run(judge, ex)
        rows.append(
            {
                "example_id": ex.example_id,
                "label": ex.label,
                "corruption": ex.corruption,
                "passed": result.passed,
                "faithfulness": result.faithfulness,
                "flags": result.flags,
                "error": result.error,
                "seconds": seconds,
            }
        )
    print()
    return summarize_judge(rows), rows


def probe_length_bias(judge: Judge, examples: list[JudgeExample], n: int = 40, seed: int = 0) -> dict[str, Any]:
    """Pad answers with content-free filler. A higher pass rate on bad answers means the judge rewards length."""
    rng = random.Random(seed)
    out: dict[str, Any] = {}
    for label in ("good", "bad"):
        pool = [e for e in examples if e.label == label]
        sample = rng.sample(pool, min(n, len(pool)))
        base, padded = [], []
        for ex in sample:
            r1, _ = _run(judge, ex)
            r2, _ = _run(judge, ex, ex.answer + PAD)
            if r1.error or r2.error:
                continue
            base.append(r1.passed)
            padded.append(r2.passed)
        a, b = _rate(base), _rate(padded)
        out[label] = {
            "n": len(base),
            "pass_rate": a,
            "padded_pass_rate": b,
            "delta": None if a is None or b is None else round(b - a, 4),
        }
    return out
