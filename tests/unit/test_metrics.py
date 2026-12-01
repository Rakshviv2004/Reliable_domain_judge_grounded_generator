from __future__ import annotations

from evaluation.agreement import cohen_kappa
from evaluation.metrics import (
    hit_at_k,
    keypoint_coverage,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    suggest_gate,
)


def test_retrieval_metrics() -> None:
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 2) == 0.5
    assert hit_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0
    assert ndcg_at_k(["a"], {"a"}, 3) == 1.0
    assert ndcg_at_k(["x", "a"], {"a"}, 3) < 1.0


def test_keypoint_coverage_is_a_lexical_proxy() -> None:
    assert keypoint_coverage("take aspirin daily with food", ["aspirin daily"]) == 1.0
    assert keypoint_coverage("take it with food", ["aspirin daily"]) == 0.0
    assert keypoint_coverage("anything", []) == 0.0


def test_suggest_gate_separates_scores() -> None:
    assert suggest_gate([5.0, 6.0, 7.0], [1.0, 2.0]) == 5.0
    assert suggest_gate([], [1.0]) is None


def test_cohen_kappa() -> None:
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
