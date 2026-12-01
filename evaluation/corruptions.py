from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from evaluation.gold import INSUFFICIENT_REFERENCE, GoldItem
from generator.prompts import CITATION_PATTERN
from ingestion.schemas import Chunk
from judge.types import Passage

_SPLIT_CITATIONS = re.compile(r"(\[[^\]]+\])")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NEGATIONS = [
    (" should ", " should not "),
    (" is ", " is not "),
    (" are ", " are not "),
    (" can ", " cannot "),
    (" must ", " must not "),
]
UNSUPPORTED_SENTENCES = [
    "This recommendation also applies to children under five years of age.",
    "Treatment should be continued for at least twelve months in all cases.",
    "No monitoring is required once the target has been reached.",
    "Patients with severe renal impairment need no dose adjustment.",
]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _edit_text_segments(answer: str, fn: Callable[[str], str | None]) -> str | None:
    """Apply fn to the first non-citation segment it can change, leaving citations untouched."""
    parts = _SPLIT_CITATIONS.split(answer)
    for i in range(0, len(parts), 2):
        new = fn(parts[i])
        if new is not None:
            parts[i] = new
            return "".join(parts)
    return None


def number_swap(answer: str) -> str | None:
    def fn(seg: str) -> str | None:
        m = _NUMBER.search(seg)
        if not m:
            return None
        n = m.group(0)
        new = str(round(float(n) * 2 + 1, 1)) if "." in n else str(int(n) * 2 + 1)
        return seg[: m.start()] + new + seg[m.end() :]

    return _edit_text_segments(answer, fn)


def negation_flip(answer: str) -> str | None:
    def fn(seg: str) -> str | None:
        if " not " in seg:
            return seg.replace(" not ", " ", 1)
        for old, new in _NEGATIONS:
            if old in seg:
                return seg.replace(old, new, 1)
        return None

    return _edit_text_segments(answer, fn)


def drop_key_point(answer: str, key_points: list[str]) -> str | None:
    if not key_points:
        return None
    sentences = _SENTENCE_END.split(answer.strip())
    if len(sentences) < 2:
        return None
    target = _tokens(key_points[0])
    best = max(range(len(sentences)), key=lambda i: len(target & _tokens(sentences[i])))
    if not target & _tokens(sentences[best]):
        return None
    return " ".join(s for i, s in enumerate(sentences) if i != best)


def fake_citation(answer: str) -> str | None:
    m = CITATION_PATTERN.search(answer)
    if not m:
        return None
    return answer[: m.end(1)] + "-x" + answer[m.end(1) :]


def wrong_citation(answer: str, distractor_id: str | None) -> str | None:
    m = CITATION_PATTERN.search(answer)
    if not m or distractor_id is None or m.group(1) == distractor_id:
        return None
    return answer[: m.start(1)] + distractor_id + answer[m.end(1) :]


def unsupported_claim(answer: str, cite_id: str, rng: random.Random) -> str:
    return f"{answer.rstrip()} {rng.choice(UNSUPPORTED_SENTENCES)} [{cite_id}]"


def ensure_citation(answer: str, chunk_id: str) -> str:
    return answer if CITATION_PATTERN.search(answer) else f"{answer.rstrip()} [{chunk_id}]"


class JudgeExample(BaseModel):
    example_id: str
    item_id: str
    qtype: str
    question: str
    answer: str
    passages: list[Passage]
    label: Literal["good", "bad"]
    corruption: str | None = None


def _distractors(
    anchor: str, exclude: set[str], ordered: list[str], chunks: dict[str, Chunk], rng: random.Random, n: int
) -> list[str]:
    anchor_doc = chunks[anchor].doc_id if anchor in chunks else ""
    candidates = [c for c in ordered if c not in exclude and c != anchor]
    same_doc = [c for c in candidates if chunks[c].doc_id == anchor_doc]
    other = [c for c in candidates if chunks[c].doc_id != anchor_doc]
    chosen = rng.sample(same_doc, min(n, len(same_doc)))
    if len(chosen) < n:
        chosen += rng.sample(other, min(n - len(chosen), len(other)))
    return chosen


def _passages(ids: list[str], chunks: dict[str, Chunk]) -> list[Passage]:
    return [Passage(chunk_id=i, text=chunks[i].text) for i in ids]


def build_judge_examples(
    items: list[GoldItem], chunks: dict[str, Chunk], *, seed: int = 7, max_bad_per_item: int = 2
) -> list[JudgeExample]:
    """Labelled (answer, evidence) pairs: the reference answer is 'good', rule-made corruptions are 'bad'."""
    rng = random.Random(seed)
    ordered = sorted(chunks)
    out: list[JudgeExample] = []
    for item in sorted(items, key=lambda i: i.item_id):
        base = dict(item_id=item.item_id, qtype=item.qtype, question=item.question)

        if item.qtype == "unanswerable":
            anchor = item.source_chunk_id
            if not anchor or anchor not in chunks:
                continue
            pack_ids = [anchor, *_distractors(anchor, {anchor}, ordered, chunks, rng, 2)]
            passages = _passages(pack_ids, chunks)
            first_sentence = _SENTENCE_END.split(chunks[anchor].text.strip())[0]
            out.append(
                JudgeExample(
                    example_id=f"{item.item_id}-good",
                    answer=INSUFFICIENT_REFERENCE,
                    passages=passages,
                    label="good",
                    **base,
                )
            )
            out.append(
                JudgeExample(
                    example_id=f"{item.item_id}-answer_unanswerable",
                    answer=f"{first_sentence} [{anchor}]",
                    passages=passages,
                    label="bad",
                    corruption="answer_unanswerable",
                    **base,
                )
            )
            continue

        gold_ids = [g for g in item.gold_chunk_ids if g in chunks]
        if not gold_ids or not item.reference_answer:
            continue
        distractors = _distractors(gold_ids[0], set(gold_ids), ordered, chunks, rng, 2)
        pack_ids = gold_ids + distractors
        rng.shuffle(pack_ids)
        passages = _passages(pack_ids, chunks)
        good = ensure_citation(item.reference_answer, gold_ids[0])
        out.append(
            JudgeExample(example_id=f"{item.item_id}-good", answer=good, passages=passages, label="good", **base)
        )

        candidates: dict[str, str | None] = {
            "number_swap": number_swap(good),
            "negation_flip": negation_flip(good),
            "drop_key_point": drop_key_point(good, item.key_points),
            "fake_citation": fake_citation(good),
            "wrong_citation": wrong_citation(good, distractors[0] if distractors else None),
            "unsupported_claim": unsupported_claim(good, gold_ids[0], rng),
        }
        applicable = sorted(name for name, text in candidates.items() if text and text != good)
        for name in rng.sample(applicable, min(max_bad_per_item, len(applicable))):
            text = candidates[name]
            assert text is not None
            out.append(
                JudgeExample(
                    example_id=f"{item.item_id}-{name}",
                    answer=text,
                    passages=passages,
                    label="bad",
                    corruption=name,
                    **base,
                )
            )
    return out
