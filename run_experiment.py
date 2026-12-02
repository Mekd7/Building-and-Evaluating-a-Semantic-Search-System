"""Run all retrieval systems and save machine-readable evaluation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from retrieval.data import load_dataset
from retrieval.evaluation import evaluate
from retrieval.retrievers import (
    ChunkedSemanticRetriever,
    HybridRetriever,
    IntentAliasTfidfRetriever,
    RerankedRetriever,
    SemanticRetriever,
    TfidfRetriever,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
DEFAULT_COMPARISON_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-dot-v1"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None, help="Optional model revision; the default model is pinned to the evaluated commit")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation.json")
    parser.add_argument("--include-extension", action="store_true", help="Evaluate the additional 12-query diagnostic set as well")
    parser.add_argument("--compare-model", action="append", help=f"Additional embedding model to compare (default: {DEFAULT_COMPARISON_MODEL})")
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--candidate-k", type=int, default=10, help="Candidates per first-stage retriever passed to the reranker")
    parser.add_argument("--skip-model-comparison", action="store_true")
    parser.add_argument("--skip-reranker", action="store_true")
    parser.add_argument("--skip-chunking", action="store_true")
    parser.add_argument("--skip-aliases", action="store_true")
    args = parser.parse_args()

    query_files = [args.data_dir / "queries.jsonl"]
    if args.include_extension:
        query_files.append(args.data_dir / "queries_extension.jsonl")
    documents, queries = load_dataset(args.data_dir, query_files)
    keyword = TfidfRetriever(documents)
    keyword_aliases = IntentAliasTfidfRetriever(documents)
    revision = args.revision or (DEFAULT_MODEL_REVISION if args.model == DEFAULT_MODEL else None)
    semantic = SemanticRetriever(documents, args.model, revision=revision)
    systems = {
        "TF-IDF": keyword,
        "Sentence Transformers": semantic,
        "Hybrid (RRF)": HybridRetriever(keyword, semantic),
    }
    if not args.skip_aliases:
        systems["TF-IDF (intent aliases)"] = keyword_aliases
        systems["Hybrid (RRF + intent aliases)"] = HybridRetriever(keyword_aliases, semantic)
    if not args.skip_chunking:
        systems["Sentence Transformers (sentence chunks)"] = ChunkedSemanticRetriever(
            documents, args.model, revision=revision, model=semantic.model
        )
    comparison_models = args.compare_model or [DEFAULT_COMPARISON_MODEL]
    if not args.skip_model_comparison:
        for model_name in comparison_models:
            systems[f"Model comparison ({model_name})"] = SemanticRetriever(documents, model_name)
    if not args.skip_reranker:
        if args.candidate_k < 3:
            parser.error("--candidate-k must be at least 3")
        systems["Cross-encoder reranker"] = RerankedRetriever(
            documents, keyword, semantic, model_name=args.reranker_model, candidate_k=args.candidate_k
        )
    results = evaluate(queries, systems, k=3)
    try:
        result_file = args.output.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        result_file = str(args.output)
    skipped_variants = []
    if args.skip_aliases:
        skipped_variants.append("intent aliases")
    if args.skip_chunking:
        skipped_variants.append("sentence-level chunking")
    if args.skip_model_comparison:
        skipped_variants.append("pretrained model comparison")
    if args.skip_reranker:
        skipped_variants.append("cross-encoder reranking")
    results["metadata"] = {
        "document_count": len(documents), "query_count": len(queries),
        "query_files": [path.name for path in query_files],
        "result_file": result_file,
        "model": args.model, "model_revision": revision,
        "comparison_models": comparison_models,
        "model_comparison_run": not args.skip_model_comparison,
        "reranker_model": args.reranker_model,
        "reranker_run": not args.skip_reranker,
        "reranker_candidate_k": None if args.skip_reranker else args.candidate_k,
        "chunking": None if args.skip_chunking else "sentence-level; max score per parent FAQ",
        "skipped_variants": skipped_variants,
        "improvement": "RRF, model comparison, sentence chunking, cross-encoder reranking, and intent aliases",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Documents: {len(documents)} | Queries: {len(queries)} | Model: {args.model}")
    print(f"{'System':<25} {'Hit Rate@3':>12} {'MRR@3':>10}")
    for name, metrics in results["summary"].items():
        print(f"{name:<25} {metrics['hit_rate@3']:>12.3f} {metrics['mrr@3']:>10.3f}")
    print(f"Saved detailed results to {args.output}")


if __name__ == "__main__":
    main()
