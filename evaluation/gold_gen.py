from __future__ import annotations

import json
import math
import random
import re
import zlib
from collections import defaultdict

from evaluation.gold import INSUFFICIENT_REFERENCE, GoldItem, QType
from generator.llm import LLMClient, Messages, parse_json_loose
from ingestion.schemas import Chunk

_HEAD = """ID: {chunk_id}
HEADING: {heading}
PASSAGE:
{text}

"""

PROMPTS: dict[str, str] = {
    "answerable": (
        "TASK: answerable\nYou are building an evaluation set from one guideline passage.\n"
        + _HEAD
        + "Write ONE question that a clinician could ask and that this passage fully answers.\n"
        "Write a short reference answer that uses ONLY the passage and puts the citation [{chunk_id}] after each claim.\n"
        "List 2 to 4 key points (short phrases) that any correct answer must contain.\n"
        'Return only JSON: {{"question": "...", "reference_answer": "...", "key_points": ["..."]}}'
    ),
    "trap": (
        "TASK: trap\nYou are building an evaluation set from one guideline passage.\n"
        + _HEAD
        + "Write ONE question that contains a subtle false premise, or that asks about a nearby but different "
        "population, dose or condition than the passage covers, so that a careless answer would be wrong.\n"
        "Write the correct reference answer, which corrects the premise using ONLY the passage, with the "
        "citation [{chunk_id}] after each claim.\n"
        "List 2 to 4 key points (short phrases) that a correct answer must contain.\n"
        'Return only JSON: {{"question": "...", "reference_answer": "...", "key_points": ["..."]}}'
    ),
    "unanswerable": (
        "TASK: unanswerable\nYou are building an evaluation set from one guideline passage.\n"
        + _HEAD
        + "Write ONE realistic question on the same topic that this passage does NOT answer, for example about a "
        "different drug, population or outcome. Do not answer it.\n"
        'Return only JSON: {{"question": "..."}}'
    ),
}


def pick_chunks(chunks: list[Chunk], n: int, rng: random.Random, min_words: int) -> list[Chunk]:
    """Round-robin across documents so no single document dominates."""
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        if c.n_words >= min_words:
            by_doc[c.doc_id].append(c)
    for group in by_doc.values():
        rng.shuffle(group)
    docs = sorted(by_doc)
    picked: list[Chunk] = []
    while len(picked) < n and any(by_doc.values()):
        for d in docs:
            if by_doc[d] and len(picked) < n:
                picked.append(by_doc[d].pop())
    return picked


def _messages(qtype: str, chunk: Chunk) -> Messages:
    prompt = PROMPTS[qtype].format(chunk_id=chunk.chunk_id, heading=chunk.heading, text=chunk.text)
    return [{"role": "user", "content": prompt}]


def _grab(text: str, pattern: str) -> str:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else ""


def template_responder(messages: Messages) -> str:
    """Dry-run question writer: builds placeholder questions from the passage. For plumbing checks only."""
    content = messages[-1]["content"]
    task = _grab(content, r"TASK: (\w+)")
    chunk_id = _grab(content, r"ID: (\S+)")
    heading = _grab(content, r"HEADING: (.*)")
    passage = content.split("PASSAGE:\n", 1)[1].split("\n\n", 1)[0]
    first = re.split(r"(?<=[.!?])\s+", passage.strip())[0]
    words = first.split()
    if task == "unanswerable":
        tag = zlib.crc32(chunk_id.encode("utf-8")) % 997
        return json.dumps({"question": f"What dose of drug-{tag} does the guideline recommend for {heading.lower()}?"})
    lead = " ".join(words[:8])
    question = f"What is stated about: {lead}?" if task == "answerable" else f"Is it true that the opposite of: {lead}?"
    return json.dumps(
        {
            "question": question,
            "reference_answer": f"{first} [{chunk_id}]",
            "key_points": [" ".join(words[:3]), " ".join(words[3:6]) or " ".join(words[:3])],
        }
    )


def generate_candidates(
    llm: LLMClient,
    chunks: list[Chunk],
    *,
    n_answerable: int,
    n_trap: int,
    n_unanswerable: int,
    seed: int,
    min_chunk_words: int = 60,
) -> list[GoldItem]:
    rng = random.Random(seed)
    plan: list[QType] = []
    plan.extend("answerable" for _ in range(n_answerable))
    plan.extend("trap" for _ in range(n_trap))
    plan.extend("unanswerable" for _ in range(n_unanswerable))
    rng.shuffle(plan)
    pool = pick_chunks(chunks, len(plan), rng, min_chunk_words)

    items: list[GoldItem] = []
    for chunk, qtype in zip(pool, plan, strict=False):
        try:
            data = parse_json_loose(llm.complete(_messages(qtype, chunk), temperature=0.3, max_tokens=500))
            question = str(data["question"]).strip()
        except (ValueError, KeyError):
            continue
        if not question:
            continue
        item_id = f"g{len(items) + 1:04d}"
        if qtype == "unanswerable":
            items.append(
                GoldItem(
                    item_id=item_id,
                    qtype=qtype,
                    question=question,
                    reference_answer=INSUFFICIENT_REFERENCE,
                    source_chunk_id=chunk.chunk_id,
                    source_doc_id=chunk.doc_id,
                )
            )
            continue
        reference = str(data.get("reference_answer", "")).strip()
        if not reference:
            continue
        if f"[{chunk.chunk_id}]" not in reference:
            reference = f"{reference} [{chunk.chunk_id}]"
        points = [str(p).strip() for p in data.get("key_points", []) if str(p).strip()]
        items.append(
            GoldItem(
                item_id=item_id,
                qtype=qtype,
                question=question,
                reference_answer=reference,
                key_points=points,
                gold_chunk_ids=[chunk.chunk_id],
                source_chunk_id=chunk.chunk_id,
                source_doc_id=chunk.doc_id,
            )
        )
    return items


def split_counts(total: int, mix: dict[str, float], overgenerate: float) -> tuple[int, int, int]:
    target = math.ceil(total * overgenerate)
    n_trap = round(target * mix["trap"])
    n_unans = round(target * mix["unanswerable"])
    return target - n_trap - n_unans, n_trap, n_unans
