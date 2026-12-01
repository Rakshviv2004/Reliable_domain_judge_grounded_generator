from __future__ import annotations

from evaluation.gold_gen import generate_candidates, split_counts, template_responder
from generator.llm import FakeLLM
from tests.helpers import make_chunk


def test_generate_candidates_with_template_responder() -> None:
    text = "Start aspirin daily for adults. " * 16
    chunks = [make_chunk(f"d{i}#sec1#p1", text) for i in range(6)]
    items = generate_candidates(
        FakeLLM(template_responder), chunks, n_answerable=3, n_trap=1, n_unanswerable=1, seed=1, min_chunk_words=60
    )
    counts = {q: sum(i.qtype == q for i in items) for q in ("answerable", "trap", "unanswerable")}
    assert counts == {"answerable": 3, "trap": 1, "unanswerable": 1}
    for item in items:
        if item.qtype != "unanswerable":
            assert f"[{item.gold_chunk_ids[0]}]" in item.reference_answer
        else:
            assert item.gold_chunk_ids == [] and item.source_chunk_id


def test_split_counts_cover_the_overgenerated_total() -> None:
    n_ans, n_trap, n_unans = split_counts(100, {"answerable": 0.7, "trap": 0.15, "unanswerable": 0.15}, 1.4)
    assert n_ans + n_trap + n_unans == 140 and n_trap == 21 and n_unans == 21
