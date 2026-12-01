# Phase 1 baseline report

## Retrieval (25 scored items)

| Mode | Level | Recall@5 | Hit@5 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| bm25 | chunk | 0.000 | 0.000 | 0.000 | 0.000 |
| bm25 | doc | 0.000 | 0.000 | 0.000 | 0.000 |
| dense | chunk | 0.960 | 0.960 | 0.873 | 0.905 |
| dense | doc | 1.000 | 1.000 | 0.887 | 0.916 |
| hybrid | chunk | 0.960 | 0.960 | 0.873 | 0.905 |
| hybrid | doc | 1.000 | 1.000 | 0.887 | 0.916 |
| hybrid_rerank | chunk | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid_rerank | doc | 1.000 | 1.000 | 1.000 | 1.000 |

Evidence gate (hybrid_rerank): mean top score 5.226 for answerable questions vs -5.423 for unanswerable. Suggested `min_score`: 3.067.
