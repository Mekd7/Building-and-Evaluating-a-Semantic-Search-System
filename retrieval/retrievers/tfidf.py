"""TF-IDF retrieval implementations."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .base import document_text


class TfidfRetriever:
    def __init__(self, documents: list[dict[str, Any]], include_aliases: bool = False):
        self.documents = documents
        self.include_aliases = include_aliases
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([self._indexed_text(d) for d in documents])

    def _indexed_text(self, document: dict[str, Any]) -> str:
        text = document_text(document)
        if self.include_aliases:
            text += " " + " ".join(document.get("aliases", []))
        return text

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        vector = self.vectorizer.transform([query])
        scores = cosine_similarity(vector, self.matrix).ravel()
        indices = np.argsort(-scores, kind="stable")[:top_k]
        return [{"id": self.documents[i]["id"], "score": float(scores[i])} for i in indices]


class IntentAliasTfidfRetriever(TfidfRetriever): #inherits from TfidfRetriever and set the include_aliases to True
    """TF-IDF variant that also indexes authored intent aliases."""

    def __init__(self, documents: list[dict[str, Any]]):
        super().__init__(documents, include_aliases=True) #super() calls the parent class constructor
