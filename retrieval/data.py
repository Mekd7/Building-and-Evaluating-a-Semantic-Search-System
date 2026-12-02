"""Dataset loading and validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_dataset(
    data_dir: Path, query_files: list[Path] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    documents = read_jsonl(data_dir / "documents.jsonl")
    query_files = query_files or [data_dir / "queries.jsonl"]
    queries = [query for path in query_files for query in read_jsonl(path)]
    doc_ids = {d["id"] for d in documents}  #set comprehension of the ids of the documents
    if len(doc_ids) != len(documents):
        raise ValueError("Document IDs must be unique") 
    if len(queries) < 10:                                  #beacuse we need at least 10 test queries
        raise ValueError("The evaluation requires at least 10 queries")
    query_ids = [q["id"] for q in queries]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Query IDs must be unique across all query files")
    unknown = {doc_id for q in queries for doc_id in q["relevant"]} - doc_ids
    if unknown:
        raise ValueError(f"Queries reference unknown document IDs: {sorted(unknown)}")
    if any(not q.get("query") or not q.get("relevant") for q in queries):
        raise ValueError("Every query needs text and at least one relevant document ID")
    if any(not d.get("title") or not d.get("text") for d in documents):
        raise ValueError("Every document must have a title and non-empty text")
    return documents, queries

