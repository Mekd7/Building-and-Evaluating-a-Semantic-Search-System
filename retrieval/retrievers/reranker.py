"""Cross-encoder reranking implementations."""
from __future__ import annotations

from typing import Any

import numpy as np
from sentence_transformers import CrossEncoder

from .base import Retriever, document_text


class RerankedRetriever:
    """Rerank the union of lexical and semantic candidates with a cross-encoder."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        keyword: Retriever,
        semantic: Retriever,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", # a model that reevaluate the relevence of documents
        candidate_k: int = 10,
    ):
        self.documents = {document["id"]: document for document in documents}
        self.keyword = keyword
        self.semantic = semantic
        self.candidate_k = candidate_k
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        candidate_ids = dict.fromkeys( #combines their document IDs into one collection
            item["id"]
            for ranking in ( #both retreivers return their top 10 candidates
                self.keyword.search(query, self.candidate_k),
                self.semantic.search(query, self.candidate_k),
            )
            for item in ranking
        )
        candidates = list(candidate_ids)
        pairs = [(query, document_text(self.documents[doc_id])) for doc_id in candidates]
        scores = np.asarray(self.model.predict(pairs, batch_size=32, show_progress_bar=False)).reshape(-1)
        ranked = sorted(zip(candidates, scores), key=lambda pair: (-float(pair[1]), pair[0]))[:top_k]
        return [{"id": doc_id, "score": float(score)} for doc_id, score in ranked]
