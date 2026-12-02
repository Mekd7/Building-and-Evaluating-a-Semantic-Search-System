"""Information retrieval metrics and result serialization."""
from __future__ import annotations

from typing import Any


def query_metrics(ranked_ids: list[str], relevant_ids: set[str], k: int = 3) -> dict[str, float]:
    top = ranked_ids[:k]
    reciprocal_rank = next((1.0 / rank for rank, doc_id in enumerate(top, 1) if doc_id in relevant_ids), 0.0)
    return {f"hit_rate@{k}": float(any(doc_id in relevant_ids for doc_id in top)), f"mrr@{k}": reciprocal_rank}


def evaluate(
    queries: list[dict[str, Any]], retrievers: dict[str, Any], k: int = 3
) -> dict[str, Any]:
    details: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, dict[str, float]] = {}
    for name, retriever in retrievers.items():
        rows = []
        for query in queries:
            results = retriever.search(query["query"], top_k=k)
            metrics = query_metrics([item["id"] for item in results], set(query["relevant"]), k)
            rows.append({**query, "results": results, **metrics})
        details[name] = rows
        summary[name] = {
            metric: sum(row[metric] for row in rows) / len(rows)
            for metric in (f"hit_rate@{k}", f"mrr@{k}")
        }
    return {"k": k, "query_count": len(queries), "summary": summary, "details": details}

