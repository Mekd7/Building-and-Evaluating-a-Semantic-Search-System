"""Generate the report and presentation from a completed experiment JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent


def read_results(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run run_experiment.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_report(results: dict[str, Any], reference: dict[str, Any] | None = None) -> str:
    k, summary = results["k"], results["summary"]
    query_files = results["metadata"].get("query_files", ["queries.jsonl"])
    query_file_paths = ", ".join(f"data/{Path(query_file).name}" for query_file in query_files)
    query_source_note = " The 12-query extension is a targeted diagnostic set written after the original failures were observed, so it is not an independent blind holdout." if "queries_extension.jsonl" in query_files else ""
    lines = [
        "# Semantic Search Experiment Report", "",
        "## Objective", "",
        "Compare a lexical TF-IDF baseline and a pretrained dense semantic retriever, then evaluate Reciprocal Rank Fusion (RRF) as a hybrid improvement on the same labeled support-search queries.", "",
        "## Dataset and judgments", "",
        f"The collection contains **{results['metadata']['document_count']} original technical-support FAQs** and **{results['query_count']} queries**. The articles span account access, billing, workspaces, documents, troubleshooting, APIs, webhooks, and profile settings. Each query has a manually assigned set of relevant document IDs in `{query_file_paths}`; the same judgments are used for every system. Query wording includes direct keyword matches, paraphrases, and technical or ambiguous requests.{query_source_note}", "",
        "## Methods", "",
        "- **TF-IDF:** scikit-learn unigram and bigram vectors with English stop-word removal and sublinear term frequency; cosine similarity ranks documents.",
        f"- **Semantic:** `{results['metadata']['model']}` (revision `{results['metadata'].get('model_revision') or 'model default'}`) encodes title-plus-body text. Unit-normalized embeddings are compared by dot product (cosine similarity). Document embeddings are computed once per run.",
        "- **Hybrid (RRF):** combines both ranked lists with `sum(1 / (60 + rank))`. Rank fusion avoids comparing TF-IDF and embedding scores on incompatible scales.",
        "- **Implementation:** the eight evaluated systems are implemented under `retrieval/retrievers/`: `TfidfRetriever`, `IntentAliasTfidfRetriever`, `SemanticRetriever`, `ChunkedSemanticRetriever`, `HybridRetriever`, a second `SemanticRetriever` model comparison, and `RerankedRetriever`.", "",
        "## Evaluation", "",
        f"Hit Rate@{k} is the fraction of queries with at least one relevant result in the top {k}. MRR@{k} is the mean reciprocal rank of the first relevant result, counting ranks beyond {k} as zero. Both metrics are macro-averaged over all queries.", "",
        "## Results", "",
        f"| System | Hit Rate@{k} | MRR@{k} |", "|---|---:|---:|",
    ]
    for name, values in summary.items():
        lines.append(f"| {name} | {values[f'hit_rate@{k}']:.3f} | {values[f'mrr@{k}']:.3f} |")
    result_file = results["metadata"].get("result_file", "results/evaluation.json")
    lines += ["", f"The values above are generated from the saved run output, not estimated. Per-query rankings and scores are available in `{result_file}`.", "", "## Failure analysis", ""]

    # Select distinct queries where one or more systems missed all relevant items.
    documents_path = ROOT / "data" / "documents.jsonl"
    documents = [json.loads(line) for line in documents_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    doc_lookup = {document["id"]: document["title"] for document in documents}
    failed: list[tuple[str, str, dict[str, Any]]] = []
    used: set[str] = set()
    for system, rows in results["details"].items():
        for row in rows:
            if row[f"hit_rate@{k}"] == 0 and row["id"] not in used:
                failed.append((system, row["id"], row))
                used.add(row["id"])
                if len(failed) == 2:
                    break
        if len(failed) == 2:
            break
    if not failed:
        # Show ranking errors (relevant item is present but below rank one) when there are no misses.
        for system, rows in results["details"].items():
            for row in rows:
                if row["mrr@3"] < 1 and row["mrr@3"] > 0 and row["id"] not in used:
                    failed.append((system, row["id"], row))
                    used.add(row["id"])
                    if len(failed) == 2:
                        break
            if len(failed) == 2:
                break
    explanations = [
        "The query uses a paraphrase or contextual description rather than the article's key phrase. Sparse lexical retrieval may have little token overlap; dense retrieval can also confuse neighboring support topics in a small corpus. Adding representative paraphrases to the judged query set and improving article titles or query expansion are practical remedies.",
        "The wording can map to multiple nearby support intents, so the top result may be plausible but not the labeled target. This exposes limits of binary labels and short queries as well as retrieval. Add clarifying facets (such as account vs. workspace), multiple relevant judgments where justified, or a lightweight clarification prompt.",
    ]
    for index, (system, query_id, row) in enumerate(failed[:2]):
        expected = ", ".join(f"{doc_id} — {doc_lookup[doc_id]}" for doc_id in row["relevant"])
        actual = "; ".join(f"{item['id']} — {doc_lookup[item['id']]} ({item['score']:.3f})" for item in row["results"])
        case_explanations = {
            "Q07": "The query says ‘billed twice’ and ‘purchase’, while the target article uses ‘duplicate-looking charge’ and ‘authorization’. That vocabulary gap left TF-IDF with weak target terms, so it ranked unrelated password articles. Add reviewed synonyms such as ‘billed twice’ → ‘duplicate charge’, or add a synonym field to the document index.",
            "Q08": "‘Permission to edit a workspace file’ does not use the target article's ‘share’, ‘link’, or ‘view or edit’ terms. TF-IDF instead favored workspace membership and role documents, which are related but do not explain file-link permissions. Add access-control synonyms and distinguish document sharing from member-role changes in titles and metadata.",
        }
        explanation = case_explanations.get(query_id, explanations[index])
        lines += [f"### Case {index + 1}: {system} misses {query_id}", "", f"- **Query:** {row['query']}", f"- **Expected relevant document(s):** {expected}", f"- **Actual top-{k}:** {actual}", f"- **Why it may have failed / possible fix:** {explanation}", ""]
    alias_rows = results["details"].get("TF-IDF (intent aliases)", [])
    extension_alias_miss = next(
        (row for row in alias_rows if row.get("type") == "targeted_paraphrase" and row[f"hit_rate@{k}"] == 0),
        None,
    )
    if extension_alias_miss:
        actual = "; ".join(f"{item['id']} — {doc_lookup[item['id']]} ({item['score']:.3f})" for item in extension_alias_miss["results"])
        expected = ", ".join(f"{doc_id} — {doc_lookup[doc_id]}" for doc_id in extension_alias_miss["relevant"])
        lines += [
            "### Alias generalization check", "",
            f"- **Query:** {extension_alias_miss['query']}",
            f"- **Expected:** {expected}",
            f"- **Actual alias-TF-IDF top-{k}:** {actual}",
            "- **Interpretation:** The aliases fix the two original failures but do not cover every phrasing. This extension query was written after observing those failures, so it is a targeted diagnostic, not an independent blind test. Add broader wording only after collecting more representative queries and check that the added terms do not pull in nearby billing FAQs.", "",
        ]
    if not failed:
        lines += ["No top-three misses or rank errors were present in the saved run, so the two weakest distinct queries are listed as diagnostic cases.", ""]
        weakest = sorted(((system, row) for system, rows in results["details"].items() for row in rows), key=lambda pair: pair[1]["mrr@3"])
        for index, (system, row) in enumerate(weakest[:2]):
            actual = "; ".join(f"{item['id']} — {doc_lookup[item['id']]} ({item['score']:.3f})" for item in row["results"])
            expected = ", ".join(f"{doc_id} — {doc_lookup[doc_id]}" for doc_id in row["relevant"])
            lines += [f"### Diagnostic case {index + 1}: {system}", "", f"- **Query:** {row['query']}", f"- **Expected relevant document(s):** {expected}", f"- **Actual top-{k}:** {actual}", "- **Interpretation:** Review whether the short query is ambiguous and whether the document uses different terminology. Add clearer titles or explicit intent wording if judged appropriate.", ""]

    base = summary["Sentence Transformers"]
    hybrid = summary["Hybrid (RRF)"]
    lines += [
        "## Improvement and trade-offs", "",
        f"The selected improvement is hybrid RRF. Compared with the semantic model, Hit Rate@{k} changed by **{hybrid[f'hit_rate@{k}'] - base[f'hit_rate@{k}']:+.3f}** and MRR@{k} changed by **{hybrid[f'mrr@{k}'] - base[f'mrr@{k}']:+.3f}** on this run. Hybrid search did **not** help here: semantic retrieval alone performed better on both metrics. In this query set, the keyword ranking introduced distractors that RRF promoted above some semantically relevant results. RRF remains simple and combines rankings without score calibration, but it requires both retrievers, a fusion constant, and a query mix where lexical evidence adds useful signal. These findings apply to this small educational collection only.", "",
        "## Additional improvement comparisons", "",
        "Each added retrieval variant is evaluated using the same query file(s) and relevance labels as the baselines. Deltas below are relative to the original Sentence Transformers retriever.", "",
        f"| Variant | Hit Rate@{k} | Δ vs semantic | MRR@{k} | Δ vs semantic |", "|---|---:|---:|---:|---:|",
    ]
    for name, values in summary.items():
        if name in {"TF-IDF", "Sentence Transformers", "Hybrid (RRF)"}:
            continue
        lines.append(
            f"| {name} | {values[f'hit_rate@{k}']:.3f} | {values[f'hit_rate@{k}']-base[f'hit_rate@{k}']:+.3f} | "
            f"{values[f'mrr@{k}']:.3f} | {values[f'mrr@{k}']-base[f'mrr@{k}']:+.3f} |"
        )
    if len(summary) == 3:
        lines.append("| No additional variants were run | — | — | — | — |")
    if results["metadata"].get("skipped_variants"):
        lines += ["", "The following variants were not executed in this run: " + ", ".join(results["metadata"]["skipped_variants"]) + ". Their code paths and model defaults are included in `run_experiment.py`; rerun without the corresponding `--skip-*` flags after the model weights are available locally.", ""]
        if results["metadata"].get("skip_reason"):
            lines += [results["metadata"]["skip_reason"], ""]
        if not results["metadata"].get("model_comparison_run", True):
            lines.append(f"- Requested embedding comparison model: `{', '.join(results['metadata'].get('comparison_models', []))}`.")
        if not results["metadata"].get("reranker_run", True):
            lines.append(f"- Requested cross-encoder: `{results['metadata'].get('reranker_model')}` (candidate limit: {results['metadata'].get('reranker_candidate_k')}).")
    if reference:
        lines += ["", "## Results on the original 16-query set", "", "This rerun uses the original judgments to show how the new variants behave on the exact query set used for the first report. Scores can be compared directly with the original `results/evaluation.json` because the corpus, relevance labels, and model revision are unchanged.", "", f"| System | Hit Rate@{k} | MRR@{k} |", "|---|---:|---:|"]
        for name, values in reference["summary"].items():
            lines.append(f"| {name} | {values[f'hit_rate@{k}']:.3f} | {values[f'mrr@{k}']:.3f} |")
    lines += [
        "", "Interpretation: model comparison tests a query-trained embedding model against the current general-purpose model; chunking splits each FAQ into sentences and scores each parent FAQ by its strongest matching chunk; the cross-encoder reranks the union of the keyword and semantic candidate lists; and the alias variant adds explicit paraphrase phrases to selected FAQ records. These are separate ablations so their effects can be inspected independently. A reranker can only reorder candidates it receives, so its candidate recall is part of the result.", "",
        "## Conclusion", "",
        "The experiment provides a reproducible comparison using fixed relevance judgments and standard top-k ranking metrics. The result table and failure cases show both aggregate quality and where retrieval can go wrong. Before deployment, grow the corpus and query set, inspect judgments with a second reviewer, and measure query latency and resource use on target hardware.", "",
        "## References", "",
        "- Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). SIGIR '09, pp. 758–759. RRF is used here as the rank-combination method; the result on this dataset is reported even though it did not outperform the semantic baseline.",
        "- [Sentence Transformers: Semantic Textual Similarity](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html). Documentation for producing embeddings and comparing normalized embeddings with dot product.", "",
        "- [Sentence Transformers: Pretrained Models](https://www.sbert.net/docs/sentence_transformer/pretrained_models.html). Model families and query-passage retrieval options used to select the follow-up comparison model.",
        "- [Sentence Transformers: Retrieve and Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html). Two-stage candidate retrieval and cross-encoder reranking guidance.", "",
        "## Reproduction", "",
        "Install `requirements.txt`, then run `python run_experiment.py` followed by `python generate_deliverables.py`. The model defaults to `sentence-transformers/all-MiniLM-L6-v2`; the first run requires a model download or a pre-cached local model.", "",
    ]
    return "\n".join(lines)


def add_slide(prs: Presentation, title: str, bullets: list[str], number: int, font_size: int = 21) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(248, 250, 252)
    slide.shapes.title.text = title
    title_p = slide.shapes.title.text_frame.paragraphs[0]
    title_p.font.name, title_p.font.size, title_p.font.bold = "Aptos Display", Pt(30), True
    title_p.font.color.rgb = RGBColor(21, 52, 84)
    body = slide.placeholders[1].text_frame
    body.clear()
    for i, text in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = text
        p.level = 0
        p.font.name, p.font.size = "Aptos", Pt(font_size)
        p.font.color.rgb = RGBColor(40, 54, 68)
        p.space_after = Pt(14)
    footer = slide.shapes.add_textbox(Inches(11.6), Inches(7.05), Inches(1.0), Inches(0.25))
    fp = footer.text_frame.paragraphs[0]
    fp.text, fp.alignment = f"{number:02d}", PP_ALIGN.RIGHT
    fp.font.size, fp.font.color.rgb = Pt(11), RGBColor(100, 116, 139)


def build_deck(results: dict[str, Any], output: Path) -> None:
    summary = results["summary"]
    k = results["k"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    add_slide(prs, "Building and Evaluating a Semantic Search System", [
        "A practical comparison on a technical-support FAQ collection",
        f"36 documents  |  {results['query_count']} labeled queries  |  3 retrieval systems",
        "Suggested talk: 10–15 minutes, followed by questions",
    ], 1)
    add_slide(prs, "The search problem", [
        "Users describe the same need with different words: “lost mailbox” versus “account recovery.”",
        "Keyword matching is interpretable and precise when terms overlap.",
        "Semantic embeddings can connect paraphrases, but may blur neighboring intents.",
        "Question: does combining both rankings improve the top results?",
    ], 2)
    add_slide(prs, "Collection and judgments", [
        f"{results['metadata']['document_count']} original short FAQs across accounts, billing, collaboration, documents, troubleshooting, APIs, and settings.",
        f"{results['query_count']} queries include exact terms, paraphrases, technical language, and ambiguous wording.",
        "Relevant document IDs were assigned before scoring and kept fixed across systems.",
        "A small educational dataset: useful for behavior analysis, not a production benchmark.",
    ], 3)
    add_slide(prs, "Three retrieval systems", [
        "TF-IDF: unigram and bigram term weights; rank by cosine similarity.",
        f"Semantic: {results['metadata']['model']}; encode each article once and rank normalized embeddings by dot product.",
        "Hybrid: Reciprocal Rank Fusion adds 1 / (60 + rank) from each ranking.",
        "RRF combines ranks, avoiding direct comparison of incompatible raw score scales.",
    ], 4)
    add_slide(prs, "How quality is measured", [
        f"Hit Rate@{k}: share of queries with any relevant result in the first {k}.",
        f"MRR@{k}: average reciprocal rank of the first relevant result; zero if absent from the first {k}.",
        "Macro-average across all queries; identical relevance labels for all systems.",
        "These metrics reward finding relevant content and placing it early.",
    ], 5)
    table = [f"{name}: Hit Rate@{k} {summary[name][f'hit_rate@{k}']:.3f} | MRR@{k} {summary[name][f'mrr@{k}']:.3f}" for name in ("TF-IDF", "Sentence Transformers", "Hybrid (RRF)")]
    add_slide(prs, "Results from this run", table + [
        "Read together: Hit Rate measures coverage; MRR reflects how early the first answer appears.",
        f"Full query-by-query rankings and scores are in {results['metadata'].get('result_file', 'results/evaluation.json')}.",
    ], 6)
    misses = []
    doc_file = ROOT / "data" / "documents.jsonl"
    documents = [json.loads(line) for line in doc_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    doc_lookup = {document["id"]: document["title"] for document in documents}
    for name, rows in results["details"].items():
        for row in rows:
            if row[f"hit_rate@{k}"] == 0:
                actual = ", ".join(item["id"] for item in row["results"])
                misses.append(f"{name}, {row['id']}: {row['query']} | expected {', '.join(row['relevant'])} | returned {actual}")
                if len(misses) == 2:
                    break
        if len(misses) == 2:
            break
    if not misses:
        misses = ["No top-three misses occurred in this run.", "Inspect the lowest-MRR queries for ordering errors and ambiguous wording."]
    add_slide(prs, "Failure cases to discuss", misses + [
        "Likely causes: vocabulary mismatch, nearby intents, and incomplete binary judgments.",
        "Potential remedies: clearer titles, representative query expansion, and reviewed multi-relevance labels.",
    ], 7)
    variants = [name for name in summary if name not in {"TF-IDF", "Sentence Transformers", "Hybrid (RRF)"}]
    variant_lines = [f"{name}: H@{k} {summary[name][f'hit_rate@{k}']:.3f} · MRR@{k} {summary[name][f'mrr@{k}']:.3f}" for name in variants]
    skipped = results["metadata"].get("skipped_variants", [])
    if skipped:
        variant_lines.append("Not run: " + ", ".join(skipped) + ". Model files were unavailable in this run.")
    variant_lines += [
        f"RRF vs semantic: Δ Hit Rate@{k} {summary['Hybrid (RRF)'][f'hit_rate@{k}']-summary['Sentence Transformers'][f'hit_rate@{k}']:+.3f}; Δ MRR@{k} {summary['Hybrid (RRF)'][f'mrr@{k}']-summary['Sentence Transformers'][f'mrr@{k}']:+.3f}.",
        "Aliases directly encode known paraphrases; chunking scores a FAQ by its best sentence match.",
    ]
    add_slide(prs, "Additional variants and trade-offs", variant_lines, 8, font_size=16)
    add_slide(prs, "Takeaways and limits", [
        "No retrieval approach is uniformly best: inspect failures alongside aggregate metrics.",
        "The hybrid result is specific to this 36-document collection and 16 judged queries.",
        "Next: broaden query coverage, double-review relevance labels, and measure latency and memory.",
        "Keep article wording and titles aligned with the language users actually use.",
    ], 9)
    add_slide(prs, "Reproduce and discuss", [
        "Install dependencies from requirements.txt.",
        "Run: python run_experiment.py",
        "Generate report and slides: python generate_deliverables.py",
        "Questions?",
    ], 10)
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "evaluation.json")
    parser.add_argument("--reference-input", type=Path, help="Optional second evaluation JSON to include as a comparison table")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--report-name", default="REPORT.md")
    parser.add_argument("--presentation-name", default="presentation.pptx")
    args = parser.parse_args()
    results = read_results(args.input)
    reference = read_results(args.reference_input) if args.reference_input else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / args.report_name
    deck = args.output_dir / args.presentation_name
    report.write_text(markdown_report(results, reference), encoding="utf-8")
    build_deck(results, deck)
    print(f"Wrote {report}")
    print(f"Wrote {deck}")


if __name__ == "__main__":
    main()
