from __future__ import annotations

from generator.llm import FakeLLM, echo_responder, parse_json_loose
from generator.model import GroundedGenerator
from retrieval.config import RetrievalConfig
from retrieval.embeddings import HashingEmbedder
from retrieval.reranker import OverlapReranker
from retrieval.retriever import HybridRetriever
from retrieval.store import chunk_text_for_index
from tests.helpers import make_chunk

TEXTS = {
    "c1#sec1#p1": "Hypertension target is 140 over 90 in adults.",
    "c2#sec1#p1": "Asthma inhaler dose is two puffs for adults.",
}


def _retriever() -> HybridRetriever:
    chunks = [make_chunk(cid, text) for cid, text in TEXTS.items()]
    embedder = HashingEmbedder(dim=512)
    vectors = embedder.embed_documents([chunk_text_for_index(c) for c in chunks])
    return HybridRetriever(chunks, vectors, embedder, OverlapReranker(), RetrievalConfig())


def test_answer_separates_valid_and_fabricated_citations() -> None:
    llm = FakeLLM(["Use two puffs [c2#sec1#p1]. Also see [zzz#sec9#p9]."])
    ans = GroundedGenerator(llm, _retriever()).answer("asthma inhaler dose")
    assert ans.status == "answered"
    assert ans.citations == ["c2#sec1#p1"]
    assert ans.invalid_citations == ["zzz#sec9#p9"]


def test_model_refusal_is_detected() -> None:
    llm = FakeLLM(["INSUFFICIENT_EVIDENCE: nothing about this."])
    ans = GroundedGenerator(llm, _retriever()).answer("asthma inhaler dose")
    assert ans.status == "insufficient_evidence"


def test_evidence_gate_skips_the_llm_call() -> None:
    llm = FakeLLM(["should not be used"])
    ans = GroundedGenerator(llm, _retriever(), min_score=999.0).answer("asthma inhaler dose")
    assert ans.status == "insufficient_evidence"
    assert llm.calls == []


def test_echo_responder_and_json_parser() -> None:
    ans = GroundedGenerator(FakeLLM(echo_responder), _retriever()).answer("asthma inhaler dose")
    assert ans.citations and ans.status == "answered"
    assert parse_json_loose('noise ```json {"a": 1} ``` more') == {"a": 1}
