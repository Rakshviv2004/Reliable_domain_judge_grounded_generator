from __future__ import annotations

import pytest

from evaluation.generator_eval import evaluate_generator
from evaluation.gold import GoldItem
from evaluation.retrieval_eval import evaluate_retrieval
from generator.llm import FakeLLM, echo_responder
from generator.model import GroundedGenerator
from judge.factory import build_judge
from judge.scoring import PassPolicy
from retrieval.config import RetrievalConfig
from retrieval.embeddings import HashingEmbedder
from retrieval.reranker import OverlapReranker
from retrieval.retriever import HybridRetriever
from retrieval.store import chunk_text_for_index
from tests.helpers import make_chunk

TEXTS = {
    "c1#sec1#p1": "Hypertension target is 140 over 90 in adults.",
    "c2#sec1#p1": "Asthma inhaler dose is two puffs for adults.",
    "c3#sec1#p1": "Kidney disease needs dialysis monitoring.",
}


def _retriever(min_score: float | None = None) -> HybridRetriever:
    chunks = [make_chunk(cid, text) for cid, text in TEXTS.items()]
    embedder = HashingEmbedder(dim=512)
    vectors = embedder.embed_documents([chunk_text_for_index(c) for c in chunks])
    return HybridRetriever(chunks, vectors, embedder, OverlapReranker(), RetrievalConfig(min_score=min_score))


ITEMS = [
    GoldItem(
        item_id="g1",
        qtype="answerable",
        question="asthma inhaler dose adults",
        reference_answer="Two puffs [c2#sec1#p1].",
        key_points=["two puffs"],
        gold_chunk_ids=["c2#sec1#p1"],
    ),
    GoldItem(item_id="g2", qtype="unanswerable", question="zebra quantum"),
]


def test_evaluate_retrieval_reports_every_mode_and_a_gate() -> None:
    report = evaluate_retrieval(_retriever(), ITEMS, ks=(1, 3))
    assert report["n_items"] == 1
    assert set(report["modes"]) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    assert report["modes"]["hybrid"]["chunk_level"]["hit@1"] == 1.0
    assert report["modes"]["hybrid"]["doc_level"]["recall@3"] == 1.0
    assert "suggested_min_score" in report["gate"]


def test_evaluate_generator_counts_refusals_and_citations() -> None:
    generator = GroundedGenerator(FakeLLM(echo_responder), _retriever(), min_score=0.5)
    metrics, rows = evaluate_generator(generator, ITEMS)
    assert metrics["n_items"] == 2
    assert metrics["false_refusal_rate"] == 0.0
    assert metrics["false_answer_rate"] == 0.0  # the unanswerable question scores below the gate
    assert rows[0]["cites_gold"] is True and rows[1]["refused"] is True


def test_build_judge_rejects_unknown_names_and_missing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert build_judge("rules", PassPolicy()).name == "rules"
    with pytest.raises(ValueError):
        build_judge("nope", PassPolicy())
    monkeypatch.delenv("JUDGE_LLM_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="JUDGE_LLM_MODEL"):
        build_judge("llm_frontier", PassPolicy())
