from __future__ import annotations

from typing import Any

from evaluation.gold import GoldItem, doc_id_of
from evaluation.metrics import hit_at_k, mean, ndcg_at_k, recall_at_k, reciprocal_rank, suggest_gate
from retrieval.retriever import HybridRetriever


def _row(ranked: list[str], gold: set[str], ks: tuple[int, ...]) -> dict[str, float]:
    row: dict[str, float] = {"mrr": reciprocal_rank(ranked, gold), f"ndcg@{max(ks)}": ndcg_at_k(ranked, gold, max(ks))}
    for k in ks:
        row[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        row[f"hit@{k}"] = hit_at_k(ranked, gold, k)
    return row


def _mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: round(mean([r[key] for r in rows]), 4) for key in sorted(rows[0])} if rows else {}


def _unique_docs(chunk_ids: list[str]) -> list[str]:
    return list(dict.fromkeys(doc_id_of(c) for c in chunk_ids))


def evaluate_retrieval(
    retriever: HybridRetriever, items: list[GoldItem], ks: tuple[int, ...] = (1, 3, 5, 10)
) -> dict[str, Any]:
    scored = [it for it in items if it.qtype in ("answerable", "trap") and it.gold_chunk_ids]
    report: dict[str, Any] = {"n_items": len(scored), "modes": {}}
    for mode in retriever.available_modes():
        chunk_rows, doc_rows = [], []
        for it in scored:
            ranked = [h.chunk_id for h in retriever.retrieve(it.question, top_k=max(ks), mode=mode).hits]
            gold = set(it.gold_chunk_ids)
            chunk_rows.append(_row(ranked, gold, ks))
            doc_rows.append(_row(_unique_docs(ranked), {doc_id_of(g) for g in gold}, ks))
        report["modes"][mode] = {"chunk_level": _mean_rows(chunk_rows), "doc_level": _mean_rows(doc_rows)}

    positive: list[float] = []
    negative: list[float] = []
    for it in items:
        top = retriever.retrieve(it.question).top_score
        if top is None:
            continue
        (negative if it.qtype == "unanswerable" else positive).append(top)
    report["gate"] = {
        "mode": retriever.default_mode,
        "n_answerable_like": len(positive),
        "n_unanswerable": len(negative),
        "mean_top_score_answerable": round(mean(positive), 4),
        "mean_top_score_unanswerable": round(mean(negative), 4),
        "suggested_min_score": suggest_gate(positive, negative),
    }
    return report
