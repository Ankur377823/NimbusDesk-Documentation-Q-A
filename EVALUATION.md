# Evaluation Report

How well does the assistant retrieve the right passages and give grounded answers?
Everything here can be reproduced with:

```powershell
python scripts/run_eval.py
```

It reads `data/eval/eval_questions.csv` and writes `data/eval/eval_results.csv` (one row per
question) and `data/eval/eval_metrics.csv` (retrieval metrics).

## 1. Test set

20 questions over the 9 supplied documents.

| Type | Count | What it tests | Expected status |
|---|---|---|---|
| direct | 9 | The answer is stated in one document | `answered` |
| paraphrase | 2 | Same, but asked in different words than the document uses | `answered` |
| conflict | 4 | Two documents give different values (different versions) | `conflict` |
| ambiguous | 2 | The question does not say what it is about | `needs_clarification` |
| unanswerable | 3 | The documents do not contain the answer | `not_found` |

**How the questions were made.** I wrote them by hand after reading the documents. For every
question I wrote the expected answer and the id of the document(s) that contain it in the
`expected_answer_notes` column. The script reads the document ids (`KB-XXX-000`) from that
column and treats them as the right documents. The conflict questions come from real
disagreements in the collection, for example the usage limits document (v3.0) and the release
notes (v3.2) give different API rate limits.

**Assumptions.**
- Relevance is judged at document level, not passage level: a retrieved chunk counts as right
  if it comes from a right document.
- Ambiguous and unanswerable questions have no right document, so they are left out of the
  retrieval metrics (15 questions remain).

## 2. Retrieval quality

Is a right document in the top 5, and how high is the first one?

| Mode | Recall@5 | MRR |
|---|---|---|
| BM25 only (keywords) | 0.97 | 0.95 |
| Vector only (embeddings) | 1.00 | 0.95 |
| Hybrid (BM25 + vector, RRF) | 1.00 | 1.00 |
| Hybrid + LLM rerank | 1.00 | 1.00 |

- **Recall@5** = share of the right documents that appear in the top 5.
- **MRR** = 1 / position of the first right document, averaged over the questions.

Reading: each search alone sometimes ranks the right document second. Combining them with
Reciprocal Rank Fusion puts a right document first for all 15 questions. This is why the
system uses hybrid search.

## 3. Answer quality

Three checks, each on a different thing.

| Check | Method | Result |
|---|---|---|
| Correct status | Compare the returned status with the expected status for the question type | 20 / 20 |
| Citation correctness | Does the answer cite at least one of the right documents? (automatic) | 15 / 15 |
| Groundedness | A second LLM call acts as judge: "is every claim in the answer supported by the cited passages?" | 15 / 15 |

Status by question type: direct 9/9, paraphrase 2/2, conflict 4/4, ambiguous 2/2,
unanswerable 3/3.

Citation correctness and groundedness are measured only on the 15 answers that have
citations (`answered` and `conflict`).

## 4. Evidence-backed examples

Taken from `data/eval/eval_results.csv`. The numbers in square brackets are the citation
markers the system adds; each one points to a source passage shown with the answer.

**1. Direct (Q03)** — *What are the password length and complexity rules?*
> Passwords must be at least 12 characters and include one uppercase letter, one number, and
> one symbol [0]. Passwords expire every 90 days for standard workspaces [0].

Status `answered`. Source: KB-ACC-001, section "2. Password rules".

**2. Paraphrase (Q06)** — *What should I do when I get a 429 error?*
> When you get a 429 error, it means you have exceeded your plan's rate limit. You should wait
> for the number of seconds specified in the Retry-After header and then retry your request
> using exponential backoff [0].

Status `answered`. Source: KB-FAQ-005. The document says "HTTP 429 Too Many Requests", not
"429 error".

**3. Conflict (Q01)** — *How long is a password reset link valid?*
> There are conflicting versions regarding the validity of password reset links. According to
> version 2.0 of document KB-SEC-006, password reset links expire after 1 hour (updated
> 2025-06-01) [0]. However, version 3.1 of document KB-ACC-001 states that reset links expire
> after 24 hours (updated 2026-03-10) [1].

Status `conflict`. Sources: KB-SEC-006 section "1. Password reset" and KB-ACC-001 section
"3. Resetting a password". Both values stay visible, with version and date.

**4. Ambiguous (Q13)** — *What is the limit?*
> What limit are you referring to (e.g., rate limit, file upload limit)?

Status `needs_clarification`. No answer is guessed and nothing is cited.

**5. Unsupported (Q17)** — *Which programming languages does the official SDK support?*
> No supporting information found in the documents.

Status `not_found`. The best passage scored 0/10 in reranking, so the system refused without
asking the LLM to answer.

## 5. Failure cases

- **Ambiguous questions are the least stable.** Before the prompt was improved, both ambiguous
  questions failed: "What is the limit?" was answered as a `conflict` about rate limits, and
  "How long does it take?" came back as `not_found`. After telling the LLM to check for
  vagueness first, both pass, but in one intermediate run "What is the limit?" still returned
  `conflict`. With only 2 ambiguous questions, this behaviour is not proven.
- **The reranker over-scores a related passage.** For "What is NimbusDesk's refund policy for
  hardware devices?" (unanswerable) the reranker gave 10/10 to the general refund passage. The
  score threshold did not stop it; the answer step correctly said `not_found`. So the
  threshold alone is not a reliable "weak evidence" signal.
- **The first judge prompt was wrong.** It marked every conflict answer as not grounded,
  because it treated "two passages disagree" as an unsupported claim. The judge prompt now
  says that reporting a disagreement is fine when each value appears in a passage.

## 6. Limitations

- **Small test set.** 20 questions, written by the same person who built the system. The
  prompt was adjusted after looking at failures on these questions, so the scores are
  optimistic. A separate held-out set would be a fairer test.
- **Small collection.** With 9 short documents, retrieval is easy; a recall of 1.00 will not
  hold on a large collection.
- **The judge is the same model.** Groundedness is judged by gpt-4o-mini, the model that wrote
  the answers. It can miss its own mistakes. A human check or a stronger judge model would be
  more trustworthy.
- **Document-level relevance.** The retrieval metrics do not check that the exact right
  passage was retrieved, only the right document.
- **LLM output can vary** between runs even at temperature 0, so results can differ by a
  question.
- **No scanned PDFs.** Only PDFs with real text are supported (no OCR).
