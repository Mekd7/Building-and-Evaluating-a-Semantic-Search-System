"""Dense embedding retrieval implementations."""
from __future__ import annotations

import re
from typing import Any

from sentence_transformers import SentenceTransformer

from .base import document_text


class SemanticRetriever:
    def __init__(
        self,
        documents: list[dict[str, Any]],
        model_name: str,
        revision: str | None = None,
        model: SentenceTransformer | None = None,
        chunk_sentences: int | None = None,
    ):
        self.documents = documents
        self.model_name = model_name
        self.chunk_sentences = chunk_sentences
        self.model = model or (SentenceTransformer(model_name, revision=revision) if revision else SentenceTransformer(model_name))
        self.units = self._make_units(documents, chunk_sentences)  #Chunking gives more precise retrieval granularity.
        self.embeddings = self.model.encode( #encode process each text and converts it into dense numerical vector
            [unit["text"] for unit in self.units], normalize_embeddings=True, #normalize because it makes cos similarity equivalent to dot product 
            convert_to_numpy=True, show_progress_bar=False,
        )

    @staticmethod #static method because it doesn't access instance variables of the class, it only needs the documents and chunk_sentences
    def _make_units(documents: list[dict[str, Any]], chunk_sentences: int | None) -> list[dict[str, str]]: #prepare the texts before embedding 
        units = [] #will hold the prepared text units
        for document in documents:
            if chunk_sentences is None: #if chunck_sentence=1,units contain single sentences
                units.append({"id": document["id"], "text": document_text(document)}) #entire document text
                continue
            sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", document["text"]) if part.strip()] 
            groups = [sentences[i:i + chunk_sentences] for i in range(0, len(sentences), chunk_sentences)]
            for group in groups or [[document["text"]]]:
                units.append({"id": document["id"], "text": f"{document['title']}. {' '.join(group)}"}) #title + chunk of sentences
        return units

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        query_embedding = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        unit_scores = self.embeddings @ query_embedding
        # For chunked retrieval, keep the best-matching segment per parent FAQ.
        document_scores: dict[str, float] = {}
        for unit, score in zip(self.units, unit_scores):
            document_scores[unit["id"]] = max(document_scores.get(unit["id"], -1.0), float(score))
        ordered = sorted(document_scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
        return [{"id": doc_id, "score": score} for doc_id, score in ordered]


class ChunkedSemanticRetriever(SemanticRetriever):
    """Semantic retriever that scores FAQs by sentence-sized chunks."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        model_name: str,
        revision: str | None = None,
        model: SentenceTransformer | None = None,
        *,
        chunk_sentences: int = 1,
    ):
        super().__init__(
            documents,
            model_name,
            revision=revision,
            model=model,
            chunk_sentences=chunk_sentences,
        )
