# Building and Evaluating a Semantic Search System

This project compares a TF-IDF keyword baseline, pretrained Sentence Transformers embeddings, and a hybrid rank-fusion improvement on a small technical-support FAQ collection.

## Project contents

- `data/documents.jsonl`: 36 short, original support articles with stable document IDs.
- `data/queries.jsonl`: 16 test queries and human-assigned relevant document IDs (qrels).
- `data/queries_extension.jsonl`: 12 targeted diagnostic queries, including paraphrases and nearby intents for the two observed failure areas.
- `retrieval/data.py`: JSONL loading and dataset validation.
- `retrieval/retrievers/`: retrieval package with shared contracts in `base.py`, TF-IDF and intent-alias variants in `tfidf.py`, dense and sentence-chunked semantic retrieval in `semantic.py`, reciprocal-rank fusion in `hybrid.py`, and cross-encoder reranking in `reranker.py`.
- `retrieval/evaluation.py`: Hit Rate@3 and MRR@3 computation.
- `run_experiment.py`: experiment runner; saves full rankings and per-query metrics as JSON. It can evaluate the original query set or include the diagnostic extension.
- `generate_deliverables.py`: creates the written report and a 10–15 minute slide deck from the actual experiment output.
- `results/`: original and follow-up machine-readable evaluations, reports, and presentations.

## Requirements and setup

Python 3.10 or newer is recommended. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first semantic run downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face and caches it locally. It is a compact general-purpose model, pinned by default to commit `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` for reproducibility. On a machine without internet access, download/cache the model in advance and pass its local directory using `--model`.

## Reproduce the experiment

```powershell
python run_experiment.py
python generate_deliverables.py
```

Optional model, dataset, and output overrides:

```powershell
python run_experiment.py --model sentence-transformers/all-MiniLM-L6-v2 --data-dir data --output results/evaluation.json
```

To compare another Hub revision, pass `--revision <commit-or-tag>`; a custom model ID uses its repository default unless a revision is supplied. The chosen model and revision are recorded in the evaluation JSON.

The runner reports aggregate scores and writes full top-three results for every query and system to `results/evaluation.json`. The generator reads those exact results to produce `results/REPORT.md` and `results/presentation.pptx`. The score table and failure cases are therefore tied to the run rather than hand-entered values.

To evaluate the follow-up variants on the 28-query diagnostic set:

```powershell
python run_experiment.py --include-extension --output results/followup_evaluation.json
python run_experiment.py --output results/followup_original16.json --skip-model-comparison --skip-reranker
python generate_deliverables.py --input results/followup_evaluation.json --reference-input results/followup_original16.json --report-name FOLLOWUP_REPORT.md --presentation-name followup_presentation.pptx
```

The default follow-up run also downloads a query-oriented embedding model and a cross-encoder. If their weights are unavailable, `--skip-model-comparison` and `--skip-reranker` still run the alias and chunking experiments; the output records skipped variants explicitly. The checked-in follow-up results include both model-based variants. The extension set was written after seeing the original failures, so it is a targeted diagnostic set rather than an independent blind holdout.

## Dataset and relevance judgments

The collection contains 36 original, concise FAQs across accounts, billing, collaboration, documents, browser troubleshooting, APIs, webhooks, and profile settings. Each query's `relevant` list in `queries.jsonl` identifies all judged relevant document IDs. There are 16 queries, covering direct lexical matches, paraphrases, technical terminology, and ambiguous wording. These are small educational judgments, not an external benchmark; labels should be reviewed if the collection or intended use changes.

## Retrieval design

### TF-IDF baseline

Titles and article text are joined and vectorized with scikit-learn `TfidfVectorizer` using English stop-word removal, unigrams and bigrams, and sublinear term frequency. Query and document vectors are ranked by cosine similarity.

### Semantic retrieval

The Sentence Transformers model encodes each title-plus-text once during initialization. Embeddings are normalized, and each query is encoded once; dot products then give cosine similarity. This avoids re-encoding the fixed collection for each query and keeps the search cost small for this dataset.

### Improvement: hybrid search

Hybrid retrieval combines the keyword and semantic ranked lists with Reciprocal Rank Fusion (RRF), using `score(d) = sum(1 / (60 + rank_i(d)))`. RRF uses positions instead of raw similarity values because TF-IDF and embedding cosine scores have different scales. It can retain exact-term matches while also benefiting from paraphrase matching. It performs two ranked searches and adds a small fusion step; its trade-off is extra work and dependence on both retrievers.

### Follow-up variants

- **Model comparison:** compare the current general-purpose encoder with `sentence-transformers/multi-qa-MiniLM-L6-dot-v1`, trained for question-to-passage retrieval. The code records the model names and rankings; a run requires the model weights to be available.
- **Chunking:** split each FAQ body into sentences, include the title with each sentence, and use the strongest sentence score as the score for the parent FAQ. This tests segmentation without changing relevance IDs.
- **Reranking:** collect the union of the top `candidate-k` keyword and semantic results, then score each query-document pair with `cross-encoder/ms-marco-MiniLM-L-6-v2`. This is slower than embedding lookup and cannot recover a document missing from the candidate set.
- **Own approach: intent aliases:** add manually reviewed paraphrase phrases to selected FAQ records and include those aliases only in a separate TF-IDF index. The original baseline index and semantic article text are unchanged. This directly tests whether adding user vocabulary helps the documented lexical failures.

## Evaluation protocol

For each query, the evaluator checks whether any judged relevant document occurs in the first three results (Hit Rate@3) and the reciprocal rank of the first relevant document (MRR@3; zero if none appears in the first three). Aggregate values are macro-averages over the 16 queries. The query judgments are fixed before retrieval and are shared across all systems.

## Limitations

This collection is small, English-only, and created for this assignment. A single general-purpose embedding model is evaluated, so results do not establish universal model superiority. The judgments are binary and manually authored; they do not capture graded relevance. Hybrid RRF's performance depends on these query types and this corpus. For a production search service, measure latency and memory on representative hardware and expand the judged query set before choosing a model.

## Deliverables

- `results/REPORT.md`: dataset, method, actual comparison table, failure cases, improvement analysis, conclusions, and reproducibility notes.
- `results/presentation.pptx`: presentation deck designed for a 10–15 minute explanation plus Q&A.

