from __future__ import annotations

import random

from evaluation.corruptions import (
    build_judge_examples,
    drop_key_point,
    fake_citation,
    negation_flip,
    number_swap,
    unsupported_claim,
    wrong_citation,
)
from evaluation.gold import GoldItem
from tests.helpers import make_chunk


def test_number_swap_leaves_citations_alone() -> None:
    assert number_swap("Give 5 mg daily [d#s1#p1]. Review yearly.") == "Give 11 mg daily [d#s1#p1]. Review yearly."
    assert number_swap("No numbers here [d#s1#p1].") is None


def test_negation_flip_adds_and_removes_not() -> None:
    assert negation_flip("You should start treatment [x].") == "You should not start treatment [x]."
    assert negation_flip("You should not start treatment [x].") == "You should start treatment [x]."
    assert negation_flip("Plain text [x].") is None


def test_drop_key_point_removes_the_matching_sentence() -> None:
    answer = "Start aspirin daily [c]. Avoid alcohol [c]. Review yearly [c]."
    assert drop_key_point(answer, ["avoid alcohol"]) == "Start aspirin daily [c]. Review yearly [c]."
    assert drop_key_point("Only one sentence [c].", ["one sentence"]) is None


def test_citation_corruptions() -> None:
    assert fake_citation("A [d#s1#p1].") == "A [d#s1#p1-x]."
    assert wrong_citation("A [d#s1#p1].", "e#s1#p1") == "A [e#s1#p1]."
    assert wrong_citation("A [d#s1#p1].", None) is None
    assert unsupported_claim("A [c1].", "c1", random.Random(0)).startswith("A [c1]. ")


def _items_and_chunks() -> tuple[list[GoldItem], dict]:
    chunks = {
        f"d{i}#sec1#p1": make_chunk(f"d{i}#sec1#p1", f"The dose is {i + 2} mg daily. Avoid alcohol. Review yearly.")
        for i in range(5)
    }
    items = [
        GoldItem(
            item_id="g0001",
            qtype="answerable",
            question="What is the dose?",
            reference_answer="The dose is 2 mg daily [d0#sec1#p1]. Avoid alcohol [d0#sec1#p1].",
            key_points=["avoid alcohol"],
            gold_chunk_ids=["d0#sec1#p1"],
            source_chunk_id="d0#sec1#p1",
        ),
        GoldItem(item_id="g0002", qtype="unanswerable", question="Unrelated?", source_chunk_id="d1#sec1#p1"),
    ]
    return items, chunks


def test_build_judge_examples_is_labelled_and_deterministic() -> None:
    items, chunks = _items_and_chunks()
    a = build_judge_examples(items, chunks, seed=7, max_bad_per_item=2)
    b = build_judge_examples(items, chunks, seed=7, max_bad_per_item=2)
    assert [e.model_dump() for e in a] == [e.model_dump() for e in b]
    good = [e for e in a if e.label == "good"]
    bad = [e for e in a if e.label == "bad"]
    assert len(good) == 2 and len(bad) == 3
    assert {e.corruption for e in bad} >= {"answer_unanswerable"}
    assert all(e.corruption for e in bad)
    assert all(len(e.passages) == 3 for e in a)
