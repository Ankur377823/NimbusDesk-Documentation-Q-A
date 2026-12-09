# scripts/run_eval.py  -  run: python scripts/run_eval.py
import csv
import re
import sys

sys.path.insert(0, "src")

from rag.generation.answerer import answer_question
from rag.retrieval.hybrid import bm25_search, chunk_by_id, hybrid_search, vector_search
from rag.retrieval.reranker import rerank

QUESTIONS_FILE = "data/eval/eval_questions.csv"
RESULTS_FILE = "data/eval/eval_results.csv"
K = 5                                        # we measure "is a right document in the top 5?"

# What the system should reply for each type of question
EXPECTED_STATUS = {
    "direct": "answered",
    "paraphrase": "answered",
    "conflict": "conflict",
    "ambiguous": "needs_clarification",
    "unanswerable": "not_found",
}


def unique_docs(chunk_ids):
    """Chunk ids -> document ids, best first, without repeats."""
    docs = []
    for chunk_id in chunk_ids:
        doc_id = chunk_by_id[chunk_id]["doc_id"]
        if doc_id not in docs:
            docs.append(doc_id)
    return docs


def recall_at_k(ranked_docs, relevant, k=K):
    """Share of the right documents that appear in the top k."""
    return len(set(ranked_docs[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked_docs, relevant):
    """1 / position of the first right document (0 if none was found)."""
    for position, doc_id in enumerate(ranked_docs, start=1):
        if doc_id in relevant:
            return 1 / position
    return 0


def average(values):
    return sum(values) / len(values) if values else 0


# ---------- load the questions ----------
with open(QUESTIONS_FILE, newline="", encoding="utf-8") as f:
    questions = list(csv.DictReader(f))

modes = ["BM25 only", "Vector only", "Hybrid (RRF)", "Hybrid + rerank"]
recalls = {m: [] for m in modes}
rrs = {m: [] for m in modes}
rows = []

for q in questions:
    question = q["question"]
    expected = EXPECTED_STATUS[q["type"]]
    # the right documents are the KB-xxx-000 ids written in the notes column
    relevant = set(re.findall(r"KB-[A-Z]+-\d{3}", q["expected_answer_notes"]))

    # run the pipeline once, keep every stage's result
    candidates = hybrid_search(question)
    best = rerank(question, candidates, top_k=5)
    result = answer_question(question, best)

    # ---- retrieval metrics (only for questions that have right documents) ----
    if relevant:
        ranked = {
            "BM25 only": unique_docs(bm25_search(question)),
            "Vector only": unique_docs(vector_search(question)),
            "Hybrid (RRF)": unique_docs([c["chunk_id"] for c in candidates]),
            "Hybrid + rerank": unique_docs([c["chunk_id"] for c in best]),
        }
        for mode in modes:
            recalls[mode].append(recall_at_k(ranked[mode], relevant))
            rrs[mode].append(reciprocal_rank(ranked[mode], relevant))

    rows.append({
        "id": q["id"], "type": q["type"], "question": question,
        "expected": expected, "got": result["status"],
        "ok": result["status"] == expected,
        "best_rerank_score": best[0]["rerank_score"] if best else 0,
        "answer": result["answer"] or result["clarifying_question"] or "",
    })
    print(f"{q['id']}  {q['type']:<12} expected={expected:<19} got={result['status']:<19} "
          f"best_score={rows[-1]['best_rerank_score']}")


# ---------- summary ----------
print(f"\nRETRIEVAL (document level, top {K}) on {len(recalls['BM25 only'])} questions that have right documents")
print(f"{'Mode':<18}{'Recall@' + str(K):<12}{'MRR':<8}")
for mode in modes:
    print(f"{mode:<18}{average(recalls[mode]):<12.2f}{average(rrs[mode]):<8.2f}")

correct = sum(r["ok"] for r in rows)
print(f"\nANSWER STATUS: {correct}/{len(rows)} correct")
for r in rows:
    if not r["ok"]:
        print(f"  WRONG {r['id']} ({r['type']}): expected {r['expected']}, got {r['got']} | {r['question']}")

# help choose MIN_SCORE: answerable questions should score higher than unanswerable ones
answerable = [r["best_rerank_score"] for r in rows if r["expected"] in ("answered", "conflict")]
unanswerable = [r["best_rerank_score"] for r in rows if r["expected"] == "not_found"]
print(f"\nBEST RERANK SCORE: answerable questions min={min(answerable)}, "
      f"unanswerable questions max={max(unanswerable) if unanswerable else 'n/a'}")
print("Pick MIN_SCORE between those two numbers.")

# ---------- save everything for your report ----------
with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"\nSaved {RESULTS_FILE}")