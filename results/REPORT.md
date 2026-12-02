# Semantic Search Experiment Report

## Objective

Compare a lexical TF-IDF baseline and a pretrained dense semantic retriever, then evaluate Reciprocal Rank Fusion (RRF) as a hybrid improvement on the same labeled support-search queries.

## Dataset and judgments

The collection contains **36 original technical-support FAQs** and **16 queries**. The articles span account access, billing, workspaces, documents, troubleshooting, APIs, webhooks, and profile settings. Each query has a manually assigned set of relevant document IDs in `data/queries.jsonl`; the same judgments are used for every system. Query wording includes direct keyword matches, paraphrases, and technical or ambiguous requests.

## Methods

- **TF-IDF:** scikit-learn unigram and bigram vectors with English stop-word removal and sublinear term frequency; cosine similarity ranks documents.
- **Semantic:** `sentence-transformers/all-MiniLM-L6-v2` (revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`) encodes title-plus-body text. Unit-normalized embeddings are compared by dot product (cosine similarity). Document embeddings are computed once per run.
- **Hybrid (RRF):** combines both ranked lists with `sum(1 / (60 + rank))`. Rank fusion avoids comparing TF-IDF and embedding scores on incompatible scales.
- **Implementation:** the eight evaluated systems are implemented under `retrieval/retrievers/`: `TfidfRetriever`, `IntentAliasTfidfRetriever`, `SemanticRetriever`, `ChunkedSemanticRetriever`, `HybridRetriever`, a second `SemanticRetriever` model comparison, and `RerankedRetriever`.

## Evaluation

Hit Rate@3 is the fraction of queries with at least one relevant result in the top 3. MRR@3 is the mean reciprocal rank of the first relevant result, counting ranks beyond 3 as zero. Both metrics are macro-averaged over all queries.

## Results

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| TF-IDF | 0.688 | 0.656 |
| Sentence Transformers | 1.000 | 0.969 |
| Hybrid (RRF) | 0.875 | 0.771 |
| TF-IDF (intent aliases) | 0.875 | 0.802 |
| Hybrid (RRF + intent aliases) | 0.938 | 0.844 |
| Sentence Transformers (sentence chunks) | 1.000 | 0.969 |
| Model comparison (sentence-transformers/multi-qa-MiniLM-L6-dot-v1) | 0.875 | 0.771 |
| Cross-encoder reranker | 0.938 | 0.906 |

The values above are generated from the saved run output, not estimated. Per-query rankings and scores are available in `results/evaluation.json`.

## Failure analysis

### Case 1: TF-IDF misses Q07

- **Query:** I was billed twice for the same purchase
- **Expected relevant document(s):** D12 — Understand a duplicate charge
- **Actual top-3:** D02 — Change a password while signed in (0.166); D01 — Reset a forgotten password (0.000); D03 — Enable two-factor authentication (0.000)
- **Why it may have failed / possible fix:** The query says ‘billed twice’ and ‘purchase’, while the target article uses ‘duplicate-looking charge’ and ‘authorization’. That vocabulary gap left TF-IDF with weak target terms, so it ranked unrelated password articles. Add reviewed synonyms such as ‘billed twice’ → ‘duplicate charge’, or add a synonym field to the document index.

### Case 2: TF-IDF misses Q08

- **Query:** Give a colleague permission to edit a workspace file
- **Expected relevant document(s):** D18 — Share a document with a link, D14 — Invite a teammate
- **Actual top-3:** D25 — Resolve a file upload failure (0.197); D15 — Change a member role (0.107); D13 — Create a project workspace (0.091)
- **Why it may have failed / possible fix:** ‘Permission to edit a workspace file’ does not use the target article's ‘share’, ‘link’, or ‘view or edit’ terms. TF-IDF instead favored workspace membership and role documents, which are related but do not explain file-link permissions. Add access-control synonyms and distinguish document sharing from member-role changes in titles and metadata.

## Improvement and trade-offs

The selected improvement is hybrid RRF. Compared with the semantic model, Hit Rate@3 changed by **-0.125** and MRR@3 changed by **-0.198** on this run. Hybrid search did **not** help here: semantic retrieval alone performed better on both metrics. In this query set, the keyword ranking introduced distractors that RRF promoted above some semantically relevant results. RRF remains simple and combines rankings without score calibration, but it requires both retrievers, a fusion constant, and a query mix where lexical evidence adds useful signal. These findings apply to this small educational collection only.

## Additional improvement comparisons

Each added retrieval variant is evaluated using the same query file(s) and relevance labels as the baselines. Deltas below are relative to the original Sentence Transformers retriever.

| Variant | Hit Rate@3 | Δ vs semantic | MRR@3 | Δ vs semantic |
|---|---:|---:|---:|---:|
| TF-IDF (intent aliases) | 0.875 | -0.125 | 0.802 | -0.167 |
| Hybrid (RRF + intent aliases) | 0.938 | -0.062 | 0.844 | -0.125 |
| Sentence Transformers (sentence chunks) | 1.000 | +0.000 | 0.969 | +0.000 |
| Model comparison (sentence-transformers/multi-qa-MiniLM-L6-dot-v1) | 0.875 | -0.125 | 0.771 | -0.198 |
| Cross-encoder reranker | 0.938 | -0.062 | 0.906 | -0.062 |

Interpretation: model comparison tests a query-trained embedding model against the current general-purpose model; chunking splits each FAQ into sentences and scores each parent FAQ by its strongest matching chunk; the cross-encoder reranks the union of the keyword and semantic candidate lists; and the alias variant adds explicit paraphrase phrases to selected FAQ records. These are separate ablations so their effects can be inspected independently. A reranker can only reorder candidates it receives, so its candidate recall is part of the result.

## Conclusion

The experiment provides a reproducible comparison using fixed relevance judgments and standard top-k ranking metrics. The result table and failure cases show both aggregate quality and where retrieval can go wrong. Before deployment, grow the corpus and query set, inspect judgments with a second reviewer, and measure query latency and resource use on target hardware.

## References

- Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). SIGIR '09, pp. 758–759. RRF is used here as the rank-combination method; the result on this dataset is reported even though it did not outperform the semantic baseline.
- [Sentence Transformers: Semantic Textual Similarity](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html). Documentation for producing embeddings and comparing normalized embeddings with dot product.

- [Sentence Transformers: Pretrained Models](https://www.sbert.net/docs/sentence_transformer/pretrained_models.html). Model families and query-passage retrieval options used to select the follow-up comparison model.
- [Sentence Transformers: Retrieve and Re-Rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html). Two-stage candidate retrieval and cross-encoder reranking guidance.

## Reproduction

Install `requirements.txt`, then run `python run_experiment.py` followed by `python generate_deliverables.py`. The model defaults to `sentence-transformers/all-MiniLM-L6-v2`; the first run requires a model download or a pre-cached local model.
