"""Rank-fusion retrieval implementations."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .base import CorpusRetriever


class HybridRetriever:
    """Reciprocal Rank Fusion combines rankings without mixing score scales."""

    def __init__(self, keyword: CorpusRetriever, semantic: CorpusRetriever, rrf_k: int = 60):
        self.keyword = keyword #TF-IDF retriever
        self.semantic = semantic #Semantic retriever
        self.rrf_k = rrf_k #Rank fusion parameter

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        # Full rankings keep fusion stable even when top_k is small.
        limit = len(self.keyword.documents)
        rankings = (self.keyword.search(query, limit), self.semantic.search(query, limit))
        fused: defaultdict[str, float] = defaultdict(float)
        for ranking in rankings:
            for rank, item in enumerate(ranking, start=1):
                fused[item["id"]] += 1.0 / (self.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
        return [{"id": doc_id, "score": float(score)} for doc_id, score in ordered]
