from __future__ import annotations

from typing import Any

from evaluation.gold import GoldItem
from evaluation.metrics import keypoint_coverage, mean
from generator.model import GroundedGenerator


def evaluate_generator(
    generator: GroundedGenerator, items: list[GoldItem]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for n, item in enumerate(items, start=1):
        print(f"  generating {n}/{len(items)}", end="\r", flush=True)
        ans = generator.answer(item.question)
        gold = set(item.gold_chunk_ids)
        n_cited = len(ans.citations) + len(ans.invalid_citations)
        rows.append(
            {
                "item_id": item.item_id,
                "qtype": item.qtype,
                "question": item.question,
                "answer": ans.text,
                "status": ans.status,
                "refused": ans.status == "insufficient_evidence",
                "citation_valid_rate": len(ans.citations) / n_cited if n_cited else None,
                "cites_gold": bool(set(ans.citations) & gold) if gold else None,
                "keypoint_coverage": keypoint_coverage(ans.text, item.key_points) if item.key_points else None,
                "evidence": [{"chunk_id": h.chunk_id, "text": h.text} for h in ans.evidence],
            }
        )
    print()
    return summarize_generator(rows), rows


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(mean(clean), 4) if clean else None


def summarize_generator(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["qtype"] != "unanswerable"]
    unanswerable = [r for r in rows if r["qtype"] == "unanswerable"]
    answered = [r for r in rows if not r["refused"]]
    return {
        "n_items": len(rows),
        "false_refusal_rate": _rate([r["refused"] for r in answerable]),
        "false_answer_rate": _rate([not r["refused"] for r in unanswerable]),
        "refusal_accuracy": _rate([r["refused"] == (r["qtype"] == "unanswerable") for r in rows]),
        "uncited_answer_rate": _rate([r["citation_valid_rate"] is None for r in answered]),
        "citation_valid_rate": _avg([r["citation_valid_rate"] for r in answered]),
        "cites_gold_rate": _rate([bool(r["cites_gold"]) for r in answerable if not r["refused"]]),
        "keypoint_coverage_lexical": _avg([r["keypoint_coverage"] for r in answerable if not r["refused"]]),
    }
