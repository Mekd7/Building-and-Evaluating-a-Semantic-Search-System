# Project Report: Building and Evaluating a Semantic Search System

**Name:** Mekdelawit Andualem  
**Group:** 10

## 1. Objective

Build and evaluate a small search system over **36 technical-support FAQs**. The goal was to compare keyword search, semantic search, and several improvements using fixed relevance judgments and standard top-k metrics.

The main research question was:

> Which retrieval approach returns the correct FAQ in the top 3 most reliably, and do hybrid or enhanced variants improve over the baselines?

## 2. Main concepts

- **Corpus:** the searchable document collection (`data/documents.jsonl`, 36 FAQs).
- **Query:** a user question (`data/queries.jsonl`, 16 original queries).
- **Qrels / relevance judgments:** the known correct document IDs for each query.
- **Hit Rate@3:** fraction of queries with at least one relevant document in the top 3.
- **MRR@3:** mean reciprocal rank of the first relevant document in the top 3; earlier correct results score higher.
- **TF-IDF:** lexical baseline using term frequency and inverse document frequency.
- **Sentence Transformers:** dense semantic retrieval using pretrained embeddings.
- **Hybrid RRF:** Reciprocal Rank Fusion combines keyword and semantic rankings by rank position rather than raw score.
- **Intent aliases:** manually authored paraphrases added to selected documents for the alias-aware TF-IDF variant.
- **Sentence chunking:** splits each FAQ into sentences and keeps the best chunk score per document.
- **Model comparison:** same semantic retriever with a different pretrained embedding model.
- **Cross-encoder reranker:** slower second-stage model that scores query-document pairs and reranks candidates.

## 3. What I implemented

The code was organized into a clean `retrieval/` package:

```text
retrieval/
├── data.py                  # JSONL loading and validation
├── evaluation.py            # Hit Rate@k and MRR@k
└── retrievers/
    ├── base.py              # shared contracts and document text
    ├── tfidf.py             # TfidfRetriever, IntentAliasTfidfRetriever
    ├── semantic.py          # SemanticRetriever, ChunkedSemanticRetriever
    ├── hybrid.py            # HybridRetriever / RRF
    └── reranker.py          # RerankedRetriever / cross-encoder
```

`run_experiment.py` builds and evaluates all systems; `generate_deliverables.py` creates the report and slides from the saved JSON results.

The eight evaluated systems were:

1. TF-IDF
2. Sentence Transformers
3. Hybrid RRF
4. TF-IDF with intent aliases
5. Hybrid RRF with intent aliases
6. Sentence Transformers with sentence chunks
7. Model comparison (`multi-qa-MiniLM-L6-dot-v1`)
8. Cross-encoder reranker

## 4. Actual results

Commands run:

```powershell
python run_experiment.py
python generate_deliverables.py
```

### Original 16-query evaluation

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| TF-IDF | 0.688 | 0.656 |
| Sentence Transformers | **1.000** | **0.969** |
| Hybrid (RRF) | 0.875 | 0.771 |
| TF-IDF (intent aliases) | 0.875 | 0.802 |
| Hybrid (RRF + intent aliases) | 0.938 | 0.844 |
| Sentence Transformers (sentence chunks) | 1.000 | 0.969 |
| Model comparison | 0.875 | 0.771 |
| Cross-encoder reranker | 0.938 | 0.906 |

### 28-query diagnostic evaluation

The extra 12 queries were added after the first failures were observed, so this is a diagnostic set rather than a blind holdout.

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| Sentence Transformers | **1.000** | **0.982** |
| Sentence Transformers (sentence chunks) | 1.000 | 0.964 |
| Cross-encoder reranker | 0.929 | 0.911 |
| Hybrid (RRF + intent aliases) | 0.929 | 0.857 |
| TF-IDF (intent aliases) | 0.893 | 0.827 |
| Model comparison | 0.893 | 0.780 |
| Hybrid (RRF) | 0.857 | 0.780 |
| TF-IDF | 0.714 | 0.696 |

## 5. Failures and unsuccessful experiments

No system crashed; the unsuccessful part is that **no attempted improvement beat the semantic baseline**.

### Main failures on the original 16 queries

- **TF-IDF missed Q07, Q08, Q09, Q13, Q16** and ranked Q12 lower.
  - Q07: "billed twice" vs. document wording "duplicate charge."
  - Q08: file-edit permission confused with workspace roles.
  - Q09: restore deleted file confused with upload/size documents.
  - Q13: "receipt/accounting" vs. "invoice/billing."
  - Q16: leaked secret/integration vs. API key rotation wording.

- **Sentence Transformers had no top-3 misses**, but Q08 placed a relevant document at rank 2 instead of rank 1.

- **Hybrid RRF missed Q07 and Q09** and lowered several relevant documents in rank.

- **Intent aliases fixed Q07 and Q08** but still missed Q09 and Q13.

- **Hybrid + aliases missed only Q09** on the original set, but still trailed semantic search overall.

- **Model comparison missed Q08 and Q09** and had rank errors on Q01, Q03, and Q04.

- **Cross-encoder reranker missed Q08** and ranked Q13 lower.

### Negative results

- Hybrid RRF reduced Hit Rate@3 and MRR@3 versus Sentence Transformers.
- Intent aliases improved TF-IDF but remained below semantic search.
- Sentence chunking matched semantic retrieval on 16 queries and slightly lowered MRR on the 28-query diagnostic set.
- The query-oriented embedding model underperformed the general-purpose model.
- Cross-encoder reranking improved over plain RRF but still scored below Sentence Transformers.
- Aliases fixed observed failures but did not generalize: on the extension set, alias-aware TF-IDF still missed Q17, a new duplicate-charge paraphrase.

## 6. Conclusion

Semantic retrieval was the strongest system on this dataset. The failures were mainly **vocabulary mismatch** and **nearby-intent confusion**, not a lack of retrieval candidates alone. Hybrid fusion, aliases, chunking, model comparison, and reranking were all implemented and evaluated, but none improved over the semantic baseline here.

The results are specific to this small educational corpus. A production decision would require more queries, broader paraphrase coverage, independent label review, and latency/memory measurements.

## 7. Reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_experiment.py
python generate_deliverables.py
```

For the diagnostic extension:

```powershell
python run_experiment.py --include-extension --output results/followup_evaluation.json
```
