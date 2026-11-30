from __future__ import annotations

import math
import re

_TOKEN = re.compile(r"[a-z0-9]+")


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & gold) / len(gold) if gold else 0.0


def hit_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    return float(bool(set(retrieved[:k]) & gold))


def reciprocal_rank(retrieved: list[str], gold: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item in enumerate(retrieved[:k], start=1) if item in gold)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def keypoint_coverage(answer: str, key_points: list[str], threshold: float = 0.6) -> float:
    """Lexical proxy: a key point counts as covered if enough of its words appear in the answer."""
    if not key_points:
        return 0.0
    words = set(_TOKEN.findall(answer.lower()))
    covered = 0
    for point in key_points:
        tokens = _TOKEN.findall(point.lower())
        if tokens and sum(t in words for t in tokens) / len(tokens) >= threshold:
            covered += 1
    return covered / len(key_points)


def suggest_gate(positive_scores: list[float], negative_scores: list[float]) -> float | None:
    """Score threshold that best separates answerable (>= t) from unanswerable (< t) by balanced accuracy."""
    if not positive_scores or not negative_scores:
        return None
    best_t, best_bal = None, -1.0
    for t in sorted(set(positive_scores) | set(negative_scores)):
        tpr = sum(s >= t for s in positive_scores) / len(positive_scores)
        tnr = sum(s < t for s in negative_scores) / len(negative_scores)
        if (tpr + tnr) / 2 > best_bal:
            best_t, best_bal = t, (tpr + tnr) / 2
    return best_t
