# scripts/run_eval.py  -  run: python scripts/run_eval.py
import csv
import json
import re
import sys

sys.path.insert(0, "src")

from rag.generation.answerer import LLM_MODEL, answer_question, client
from rag.retrieval.hybrid import bm25_search, chunk_by_id, hybrid_search, vector_search
from rag.retrieval.reranker import rerank

QUESTIONS_FILE = "data/eval/eval_questions.csv"
RESULTS_FILE = "data/eval/eval_results.csv"
METRICS_FILE = "data/eval/eval_metrics.csv"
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


def is_grounded(answer, citations):
    """Ask the LLM to act as a judge: is every claim in the answer supported by the cited excerpts?"""
    excerpts = "\n\n".join(
        f"[{c['number']}] (doc {c['doc_id']}, version {c['version']}, updated {c['last_updated']})\n{c['excerpt']}"
        for c in citations
    )
    prompt = f"""Answer:
{answer}

Cited passages:
{excerpts}

Is EVERY factual claim in the answer supported by the cited passages?
The answer is allowed to say that two passages disagree: that is grounded
as long as each value it reports appears in one of the passages.
Reply in JSON: {{"grounded": true or false, "unsupported": "the unsupported claim, or empty"}}"""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(response.choices[0].message.content).get("grounded") is True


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

    # ---- answer quality (only when the system gave an answer with citations) ----
    citation_ok = grounded = ""
    if result["citations"]:
        cited_docs = {c["doc_id"] for c in result["citations"]}
        if relevant:
            citation_ok = bool(cited_docs & relevant)       # did it cite a right document?
        grounded = is_grounded(result["answer"], result["citations"])

    rows.append({
        "id": q["id"], "type": q["type"], "question": question,
        "expected": expected, "got": result["status"],
        "ok": result["status"] == expected,
        "citation_ok": citation_ok, "grounded": grounded,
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

print("  by question type:")
for qtype in EXPECTED_STATUS:
    of_type = [r for r in rows if r["type"] == qtype]
    print(f"    {qtype:<13}{sum(r['ok'] for r in of_type)}/{len(of_type)}")

with_citations = [r for r in rows if r["grounded"] != ""]
checked = [r for r in rows if r["citation_ok"] != ""]
print(f"\nANSWER QUALITY on {len(with_citations)} answers that have citations")
print(f"  cites a right document: {sum(r['citation_ok'] for r in checked)}/{len(checked)}")
print(f"  grounded (LLM judge):   {sum(r['grounded'] for r in with_citations)}/{len(with_citations)}")
for r in with_citations:
    if not r["grounded"]:
        print(f"  NOT GROUNDED {r['id']}: {r['question']}")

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

with open(METRICS_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["mode", f"recall_at_{K}", "mrr"])
    for mode in modes:
        writer.writerow([mode, round(average(recalls[mode]), 2), round(average(rrs[mode]), 2)])

print(f"\nSaved {RESULTS_FILE} and {METRICS_FILE}")