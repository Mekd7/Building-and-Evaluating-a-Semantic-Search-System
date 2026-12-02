"""Retrieval implementations for the search experiment."""
from __future__ import annotations

from importlib import import_module
from typing import Any

from .base import CorpusRetriever, Retriever, document_text

__all__ = [
    "ChunkedSemanticRetriever",
    "CorpusRetriever",
    "HybridRetriever",
    "IntentAliasTfidfRetriever",
    "RerankedRetriever",
    "Retriever",
    "SemanticRetriever",
    "TfidfRetriever",
    "document_text",
]

_LAZY_EXPORTS = {
    "ChunkedSemanticRetriever": "semantic",
    "HybridRetriever": "hybrid",
    "IntentAliasTfidfRetriever": "tfidf",
    "RerankedRetriever": "reranker",
    "SemanticRetriever": "semantic",
    "TfidfRetriever": "tfidf",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name) # importing the requested class
    globals()[name] = value  # caching the imported module
    return value # returning the requested class


def __dir__() -> list[str]:
    return sorted(__all__) # returning the list of all available classes
