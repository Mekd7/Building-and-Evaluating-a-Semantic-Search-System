"""Shared retrieval contracts and document text helpers."""
from __future__ import annotations

from typing import Any, Protocol #methods and attributes a class is expected to provide


class Retriever(Protocol):
    """Minimal interface implemented by all ranking systems."""

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        ...

#the purpose of corpus retriever is to expose the document collection it searches
class CorpusRetriever(Protocol):
    """Retriever that exposes the document collection it searches."""

    documents: list[dict[str, Any]]  

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        ...


def document_text(document: dict[str, Any]) -> str: # Helper function to extract text from a document
    return f"{document['title']}. {document['text']}"
