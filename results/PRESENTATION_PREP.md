# Presentation Prep — Building and Evaluating a Semantic Search System

This document is a beginner-friendly guide for presenting the project. It explains the concepts, walks through all eight retrieval systems, uses the actual saved results, and shows where the extra 12 queries are used.

---

## 1. The 30-second explanation

The project answers one simple question:

> When a user types a support question, which FAQ document should the system return first?

We built a small search engine over **36 technical-support FAQs** and tested it with labeled questions. For every question, we already know the correct document ID or IDs. We then run eight retrieval systems and measure whether the correct document appears near the top.

The main finding is:

> A pretrained semantic embedding model performed best. Several reasonable improvements — hybrid search, aliases, chunking, another embedding model, and reranking — were implemented and evaluated, but none beat the semantic baseline on this dataset.

That is still a good result for a presentation because it shows a real evaluation, not just a demo.

---

## 2. Beginner concepts you need before the slides

### 2.1 Corpus, query, and relevance judgment

- **Corpus / document collection:** the set of documents the system can search. Here it is `data/documents.jsonl` with 36 FAQs.
- **Query:** a user question, such as "I was billed twice for the same purchase."
- **Relevant document IDs:** the correct answer(s), stored in the query file. Example: Q07 is relevant to `D12`.
- **Qrels:** short for "query relevance judgments." In industry terms, these labels are the ground truth used for evaluation.

Important point for the presentation: the same labels are used for every system, so the comparison is fair.

### 2.2 Retrieval vs. ranking vs. evaluation

- **Retrieval** finds candidate documents.
- **Ranking** orders those candidates by relevance.
- **Evaluation** checks whether the top-ranked documents match the known relevant IDs.

In this project, every retriever returns a ranked list like:

```text
1. D12 — Understand a duplicate charge
2. D11 — Update a payment method
3. D35 — Contact customer support
```

### 2.3 Top-k and the metrics used

The evaluation uses `k = 3`, meaning only the first three results matter.

#### Hit Rate@3

Hit Rate@3 asks:

> Did at least one correct document appear anywhere in the top 3?

For one query:

- `1` if a relevant document is in positions 1, 2, or 3.
- `0` if not.

The reported Hit Rate@3 is the average across all queries.

Example: if 15 of 16 queries have a relevant document in the top 3, Hit Rate@3 = `15 / 16 = 0.938`.

#### MRR@3 — Mean Reciprocal Rank

MRR@3 asks:

> How early was the first correct document?

For one query:

- Relevant document at rank 1 → reciprocal rank `1/1 = 1.0`
- Rank 2 → `1/2 = 0.5`
- Rank 3 → `1/3 ≈ 0.333`
- Not in top 3 → `0`

MRR@3 is the average of those reciprocal ranks.

Why use both?

- **Hit Rate@3** measures whether the system found the answer at all.
- **MRR@3** measures whether it put the answer first, because users prefer the correct result at the top.

### 2.4 Score scales are not comparable

TF-IDF cosine scores and embedding dot-product scores are on different scales. You cannot simply add them together and expect a meaningful result. That is why the hybrid system uses **rank fusion** instead of score fusion.

---

## 3. The eight retrieval systems

### System 1 — TF-IDF

**Simple explanation:** keyword matching.

TF-IDF stands for Term Frequency–Inverse Document Frequency. It rewards words that appear often in a document but are not common across the whole collection. The project uses:

- title + body text
- English stop-word removal
- unigrams and bigrams
- sublinear term frequency
- cosine similarity for ranking

**Beginner analogy:** TF-IDF is like a librarian searching for the exact words on the page. It works well when the user uses the same vocabulary as the document.

**Code location:** `retrieval/retrievers/tfidf.py`

**Result on 16 queries:** Hit Rate@3 `0.688`, MRR@3 `0.656`

**Main weakness:** vocabulary mismatch. If the user says "billed twice" but the document says "duplicate charge," TF-IDF may miss the connection.

---

### System 2 — Sentence Transformers

**Simple explanation:** meaning-based search.

Sentence Transformers converts text into an embedding vector. Texts with similar meaning are placed close together in vector space. The project uses:

- model: `sentence-transformers/all-MiniLM-L6-v2`
- pinned revision: `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`
- normalized embeddings
- dot product for ranking, which equals cosine similarity for normalized vectors

**Beginner analogy:** instead of matching words, it matches meaning. "Billed twice" and "duplicate charge" can be close even if they share few words.

**Code location:** `retrieval/retrievers/semantic.py`

**Result on 16 queries:** Hit Rate@3 `1.000`, MRR@3 `0.969`

**Main weakness:** it can still confuse nearby intents in a small corpus. Example: Q08 found a relevant document, but not at rank 1.

---

### System 3 — Hybrid (RRF)

**Simple explanation:** combine two ranked lists by position, not by raw score.

RRF = Reciprocal Rank Fusion. For each document, the system adds:

```text
1 / (60 + rank_in_TF-IDF)
+ 1 / (60 + rank_in_semantic)
```

Documents that appear near the top in both rankings get the highest fused score.

**Beginner analogy:** imagine two judges ranking search results. Instead of asking them to give numeric scores, you just average their rankings.

**Why not add raw scores?** TF-IDF and embedding scores have different scales, so adding them directly would be unfair.

**Code location:** `retrieval/retrievers/hybrid.py`

**Result on 16 queries:** Hit Rate@3 `0.875`, MRR@3 `0.771`

**Important result:** hybrid search did **not** beat semantic search here. The keyword ranking introduced distractors that RRF promoted above better semantic results.

---

### System 4 — TF-IDF with intent aliases

**Simple explanation:** give TF-IDF extra synonyms.

Some documents have an `aliases` field. Example: `D12` includes phrases like "billed twice," "charged twice," "double charge," and "duplicate transaction." The alias-aware TF-IDF retriever appends those phrases to the indexed text.

Only four documents currently have aliases: `D12`, `D14`, `D15`, and `D18`.

**Beginner analogy:** it is like adding a "users also call this..." section to selected FAQ records.

**Code location:** `retrieval/retrievers/tfidf.py` → `IntentAliasTfidfRetriever`

**Result on 16 queries:** Hit Rate@3 `0.875`, MRR@3 `0.802`

**What it fixed:** Q07 and Q08, the two original TF-IDF failures.

**What it did not fix:** Q09 and Q13 still missed; aliases only cover the phrases someone manually added.

---

### System 5 — Hybrid RRF + intent aliases

**Simple explanation:** combine alias-aware TF-IDF with semantic search using RRF.

This is the hybrid system, but the lexical side now uses `IntentAliasTfidfRetriever` instead of plain TF-IDF.

**Code location:** `run_experiment.py` creates `HybridRetriever(keyword_aliases, semantic)`

**Result on 16 queries:** Hit Rate@3 `0.938`, MRR@3 `0.844`

**Interpretation:** it improved over plain hybrid RRF, but still did not beat Sentence Transformers.

---

### System 6 — Sentence Transformers with sentence chunks

**Simple explanation:** search smaller pieces of each FAQ.

Instead of embedding the whole article as one unit, this variant splits each FAQ body into sentences. Each sentence chunk includes the document title, gets embedded, and the parent FAQ keeps the best chunk score.

**Beginner analogy:** instead of summarizing a whole article in one vector, you search paragraph by paragraph and keep the best paragraph match.

**Code location:** `retrieval/retrievers/semantic.py` → `ChunkedSemanticRetriever`

**Result on 16 queries:** Hit Rate@3 `1.000`, MRR@3 `0.969`

**Interpretation:** on the original 16 queries, chunking did not change the result. On the 28-query diagnostic set, Hit Rate@3 stayed `1.000` but MRR@3 decreased slightly from `0.982` to `0.964`.

---

### System 7 — Model comparison

**Simple explanation:** try a different embedding model.

This is not a new retrieval algorithm. It is the same `SemanticRetriever`, but with a different pretrained model:

- comparison model: `sentence-transformers/multi-qa-MiniLM-L6-dot-v1`
- intended use: question-to-passage retrieval

**Beginner analogy:** same search strategy, different brain.

**Code location:** `run_experiment.py` adds `SemanticRetriever(documents, model_name)` for each comparison model.

**Result on 16 queries:** Hit Rate@3 `0.875`, MRR@3 `0.771`

**Interpretation:** the query-oriented model did not outperform the general-purpose `all-MiniLM-L6-v2` model on this dataset.

---

### System 8 — Cross-encoder reranker

**Simple explanation:** a second-stage judge.

First, the system collects candidates from TF-IDF and semantic search. Then a cross-encoder model scores each query-document pair directly and reranks them.

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

**Beginner analogy:** bi-encoders are fast because they embed query and document separately. A cross-encoder is slower because it looks at the query and document together, like a strict judge reading both at once.

**Code location:** `retrieval/retrievers/reranker.py`

**Result on 16 queries:** Hit Rate@3 `0.938`, MRR@3 `0.906`

**Key limitation:** reranking can only reorder candidates it receives. If the correct document is missing from the candidate set, the reranker cannot recover it. This happened on Q08.

---

## 4. Actual results

### 4.1 Original 16-query evaluation

Command run:

```powershell
python run_experiment.py
python generate_deliverables.py
```

Saved output: `results/evaluation.json`

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| TF-IDF | 0.688 | 0.656 |
| Sentence Transformers | **1.000** | **0.969** |
| Hybrid (RRF) | 0.875 | 0.771 |
| TF-IDF (intent aliases) | 0.875 | 0.802 |
| Hybrid (RRF + intent aliases) | 0.938 | 0.844 |
| Sentence Transformers (sentence chunks) | 1.000 | 0.969 |
| Model comparison (`multi-qa-MiniLM-L6-dot-v1`) | 0.875 | 0.771 |
| Cross-encoder reranker | 0.938 | 0.906 |

**Talking point:** Sentence Transformers and its sentence-chunked variant tied on the 16-query set. Every attempted improvement stayed below the semantic baseline on MRR@3.

### 4.2 28-query diagnostic evaluation

Command pattern:

```powershell
python run_experiment.py --include-extension --output results/followup_evaluation.json
```

Saved output: `results/followup_evaluation.json`

| System | Hit Rate@3 | MRR@3 |
|---|---:|---:|
| Sentence Transformers | **1.000** | **0.982** |
| Sentence Transformers (sentence chunks) | 1.000 | 0.964 |
| Cross-encoder reranker | 0.929 | 0.911 |
| Hybrid (RRF + intent aliases) | 0.929 | 0.857 |
| TF-IDF (intent aliases) | 0.893 | 0.827 |
| Model comparison (`multi-qa-MiniLM-L6-dot-v1`) | 0.893 | 0.780 |
| Hybrid (RRF) | 0.857 | 0.780 |
| TF-IDF | 0.714 | 0.696 |

**Talking point:** the same pattern held on the larger diagnostic set — semantic retrieval remained strongest, and the attempted improvements did not surpass it.

---

## 5. Failure analysis

### 5.1 Failure types to explain

Use these beginner-friendly categories during the presentation:

1. **Vocabulary mismatch** — the user and document use different words for the same idea.
   - Example: "billed twice" vs. "duplicate charge."

2. **Intent ambiguity** — the query could mean several nearby support topics.
   - Example: "permission to edit a workspace file" could mean document sharing or workspace roles.

3. **Candidate recall failure** — the correct document never reaches the reranker.
   - Example: cross-encoder reranking cannot fix Q08 if D18/D14 are not good candidates.

4. **Alias coverage failure** — manually added aliases help known cases but do not cover every paraphrase.
   - Example: aliases fixed Q07/Q08 but still missed Q17.

5. **Nearby-intent confusion** — the system retrieves a plausible but wrong document.
   - Example: "add a new employee" can drift toward workspace creation or member roles instead of inviting a teammate.

### 5.2 Top-3 misses on the original 16 queries

| System | Top-3 misses | Hit but lower rank |
|---|---|---|
| TF-IDF | Q07, Q08, Q09, Q13, Q16 | Q12 |
| Sentence Transformers | none | Q08 |
| Hybrid (RRF) | Q07, Q09 | Q08, Q12, Q13 |
| TF-IDF (intent aliases) | Q09, Q13 | Q12, Q16 |
| Hybrid (RRF + intent aliases) | Q09 | Q08, Q12, Q13 |
| Sentence Transformers (sentence chunks) | none | Q08 |
| Model comparison | Q08, Q09 | Q01, Q03, Q04 |
| Cross-encoder reranker | Q08 | Q13 |

### 5.3 Case studies to present

#### Case 1: Q07 — duplicate charge vocabulary gap

- Query: "I was billed twice for the same purchase"
- Expected: `D12 — Understand a duplicate charge`
- TF-IDF top 3: `D02`, `D01`, `D03` — unrelated password/security articles.
- Why it failed: the query uses billing words that do not overlap enough with D12's wording.
- What fixed it: intent aliases added phrases like "billed twice" and "double charge" to D12.

#### Case 2: Q08 — file permission vs. workspace roles

- Query: "Give a colleague permission to edit a workspace file"
- Expected: `D18 — Share a document with a link`, `D14 — Invite a teammate`
- Sentence Transformers top 3: `D15`, `D14`, `D17` — relevant D14 appears at rank 2, so MRR@3 = 0.5.
- Cross-encoder reranker top 3: `D15`, `D16`, `D21` — missed both expected documents.
- Lesson: semantic search found a relevant item but not first; reranking could not recover because the candidate pool/ranking was poor.

#### Case 3: Q17 — alias generalization failure

- Query: "There are two transactions for one order on my card statement"
- Expected: `D12`
- Alias-aware TF-IDF top 3: `D11`, `D35`, `D01` — missed.
- Semantic search top result: `D12` — correct.
- Lesson: aliases are manually curated. They fixed the observed Q07 phrasing but did not generalize to a new billing paraphrase.

#### Case 4: Q22 — nearby workspace intent

- Query: "Add a new employee to our workspace"
- Expected: `D14 — Invite a teammate`
- Several systems ranked `D13 — Create a project workspace` or `D15 — Change a member role` above D14.
- Semantic search still got D14 at rank 1.
- Lesson: workspace-related documents are semantically close, so intent boundaries matter.

#### Case 5: Q09 — restore deleted file

- Query: "Bring back a file I accidentally removed"
- Expected: `D19 — Restore a deleted document`
- TF-IDF and hybrid variants drifted toward file upload/size documents such as `D25` and `D26`.
- Lesson: "file" is a weak keyword here; the real intent is restoration/Trash, not upload limits.

---

## 6. Why the extra 12 queries exist and where they are used

### 6.1 Why they were added

The original 16 queries were the fixed evaluation set. After the first run, two clear failures appeared:

- Q07: duplicate charge vocabulary mismatch
- Q08: file permission vs. workspace role ambiguity

The team then added 12 diagnostic queries to check whether the fixes generalized or only memorized the original failures.

Important caveat for the presentation:

> The extension was written **after** observing the failures. It is a targeted diagnostic set, not a blind holdout. It can show whether an approach generalizes to nearby phrasing, but it cannot prove unbiased improvement.

### 6.2 Where the extra queries are used

The extension lives in:

```text
data/queries_extension.jsonl
```

It is **not** used by the default command:

```powershell
python run_experiment.py
```

It is used only when the flag is passed:

```powershell
python run_experiment.py --include-extension --output results/followup_evaluation.json
```

In `run_experiment.py`, the logic is:

```python
query_files = [args.data_dir / "queries.jsonl"]
if args.include_extension:
    query_files.append(args.data_dir / "queries_extension.jsonl")
documents, queries = load_dataset(args.data_dir, query_files)
```

Then `load_dataset()` concatenates the selected files and `evaluate()` treats all queries the same way.

Outputs produced from the extension run:

- `results/followup_evaluation.json` — 28-query machine-readable results
- `results/followup_original16.json` — original-16 rerun for comparison
- `results/FOLLOWUP_REPORT.md` — generated report
- `results/followup_presentation.pptx` — generated deck

### 6.3 What the extension queries test

| Query | Type | Relevant doc(s) | What it probes |
|---|---|---|---|
| Q17 | targeted paraphrase | D12 | New duplicate-charge wording not covered by aliases |
| Q18 | targeted paraphrase | D12 | Another duplicate-charge phrasing |
| Q19 | technical | D12 | Authorization vs. settlement terminology |
| Q20 | targeted paraphrase | D18 | File edit access through a shared link |
| Q21 | targeted paraphrase | D18, D14 | Granting teammate editor access |
| Q22 | paraphrase | D14 | "Add employee" vs. "invite teammate" |
| Q23 | nearby intent | D15 | Change member permissions/viewer to editor |
| Q24 | technical | D26, D25 | File size limit exceeded |
| Q25 | paraphrase | D19 | Restore accidentally deleted document |
| Q26 | paraphrase | D04 | Lost company email/account recovery |
| Q27 | technical | D29 | API HTTP 429 rate limit |
| Q28 | nearby intent | D16 | Remove former employee access |

**Key extension finding:** semantic search handled all 28 queries with no top-3 misses. Alias-aware TF-IDF fixed Q07/Q08 but still missed Q17, showing that manual aliases need broader coverage.

---

## 7. System-by-system presenter notes

### TF-IDF

Say:

> TF-IDF is the lexical baseline. It is fast, interpretable, and strong when the query uses the same words as the article. Its weakness is paraphrase: if the user says "billed twice" and the article says "duplicate charge," the overlap may be too small.

Result to show:

- 16 queries: `0.688 / 0.656`
- 28 queries: `0.714 / 0.696`

Failure to mention:

- Missed Q07, Q08, Q09, Q13, Q16 on the original set.

### Sentence Transformers

Say:

> This is the semantic baseline. It embeds each FAQ once, embeds the query, and ranks by cosine similarity. It captures meaning rather than exact words, which is why it handled paraphrases better.

Result to show:

- 16 queries: `1.000 / 0.969`
- 28 queries: `1.000 / 0.982`

Failure to mention:

- No top-3 misses on either evaluated set.
- Only notable imperfection: Q08 had a relevant document at rank 2, not rank 1.

### Hybrid RRF

Say:

> Hybrid search tries to get the best of both worlds by fusing ranks instead of scores. In theory it should keep exact matches while adding semantic understanding. In practice, on this dataset it hurt performance because the lexical ranking promoted distractors.

Result to show:

- 16 queries: `0.875 / 0.771`
- 28 queries: `0.857 / 0.780`

Failure to mention:

- Missed Q07 and Q09 on the original set.
- Improved some hits but lowered MRR because relevant documents appeared lower.

### TF-IDF with intent aliases

Say:

> This is a targeted fix for lexical failure. We added manually reviewed paraphrases to four documents and indexed them only in this variant. It fixed the two original failures, but it is not a general solution.

Result to show:

- 16 queries: `0.875 / 0.802`
- 28 queries: `0.893 / 0.827`

Failure to mention:

- Still missed Q09 and Q13 on the original set.
- On the extension set, it missed Q17, proving aliases do not automatically generalize.

### Hybrid RRF + intent aliases

Say:

> This combines the alias-aware lexical retriever with semantic search. It improved over plain hybrid RRF, but still did not beat semantic retrieval alone.

Result to show:

- 16 queries: `0.938 / 0.844`
- 28 queries: `0.929 / 0.857`

Failure to mention:

- Missed Q09 on the original set and Q09/Q17 on the extension set.

### Sentence Transformers with sentence chunks

Say:

> Instead of embedding a whole FAQ as one vector, we split it into sentences and keep the best chunk score for the parent document. The idea is to help long or multi-topic articles. On this dataset, the FAQs are already short, so chunking did not help.

Result to show:

- 16 queries: `1.000 / 0.969`
- 28 queries: `1.000 / 0.964`

Failure to mention:

- Matched semantic retrieval on the original set.
- Slight MRR decrease on the extension set, so it is not an improvement here.

### Model comparison

Say:

> This tests whether a model trained specifically for question-to-passage retrieval beats the general-purpose model. It did not. That is a useful negative result: a model name or intended use does not guarantee better performance on your data.

Result to show:

- 16 queries: `0.875 / 0.771`
- 28 queries: `0.893 / 0.780`

Failure to mention:

- Missed Q08 and Q09 on the original set.
- Had several rank errors on the original set: Q01, Q03, Q04.

### Cross-encoder reranker

Say:

> A cross-encoder is a stronger but slower scorer. It reads the query and document together and reranks candidates from the first-stage retrievers. It improved over plain RRF, but it still could not beat the semantic baseline.

Result to show:

- 16 queries: `0.938 / 0.906`
- 28 queries: `0.929 / 0.911`

Failure to mention:

- Missed Q08 entirely on the original set.
- Missed Q08 and Q22 on the extension set.
- Key limitation: it can only reorder candidates it receives.

---

## 8. Likely questions and answers

### Q: Why did hybrid search perform worse?

A: RRF combines ranks, which is reasonable, but it still depends on the quality of both input rankings. TF-IDF introduced distractors for paraphrased queries, and RRF promoted some of those distractors above stronger semantic results. On this dataset, the semantic ranking was already very strong, so adding lexical ranks mostly added noise.

### Q: Why not just add the raw TF-IDF and semantic scores?

A: The two scores are on different scales. TF-IDF cosine similarity and embedding dot product do not mean the same thing numerically. RRF avoids that problem by using ranks instead of raw scores.

### Q: Did aliases solve the problem?

A: They solved the two original observed failures, Q07 and Q08, but they did not solve the general problem. The extension set showed a new duplicate-charge paraphrase, Q17, that aliases still missed. Aliases are useful but require broad, representative coverage.

### Q: Why did the cross-encoder reranker not win?

A: A reranker can only reorder candidates it receives. If the first-stage candidate set is weak or the correct document is ranked poorly before reranking, the cross-encoder may not recover it. It improved over plain RRF but remained below the semantic baseline.

### Q: Is 16 queries enough?

A: No. It is enough for a small reproducible assignment, but not enough for strong production conclusions. The 12-query extension helps diagnose generalization, but it was written after seeing failures, so it is not a blind holdout.

### Q: Did any experiment fail to run?

A: No. All eight systems ran successfully in the latest completed run. The negative result is scientific, not technical: the attempted improvements did not beat the semantic baseline.

### Q: What would you do next?

A: Expand the query set, add more representative paraphrases or synonym metadata, test on a larger corpus, review relevance labels with a second person, and measure latency/memory before choosing a production system.

---

## 9. Suggested 10–15 minute slide outline

1. **Title** — Building and Evaluating a Semantic Search System
   - 36 FAQs, 16 original queries, 8 retrieval systems.

2. **Problem** — users ask questions in many ways; search must return the right FAQ quickly.

3. **Dataset and labels** — documents, queries, relevant IDs, fixed judgments.

4. **Metrics** — Hit Rate@3 and MRR@3 with a simple example.

5. **Baseline systems** — TF-IDF and Sentence Transformers.

6. **Results table** — show both 16-query and 28-query tables.

7. **Failure analysis** — Q07/Q08 vocabulary and intent ambiguity.

8. **Improvements tried** — RRF, aliases, chunking, model comparison, reranker.

9. **Why improvements did not win** — score scales, candidate recall, alias coverage, small corpus.

10. **Takeaways and next steps** — semantic search won here; expand data before generalizing.

---

## 10. One-sentence summary for the presentation

> I built and evaluated eight retrieval systems on a labeled FAQ search task; semantic embeddings were the strongest approach, while hybrid fusion, aliases, chunking, model comparison, and reranking were implemented and tested but did not outperform the semantic baseline on this dataset.
