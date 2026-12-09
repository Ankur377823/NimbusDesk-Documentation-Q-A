# scripts/ask.py  -  run: python scripts/ask.py "How long is a password reset link valid?"
import sys
sys.path.insert(0, "src")

from rag.retrieval.hybrid import hybrid_search
from rag.retrieval.reranker import rerank
from rag.generation.answerer import answer_question

question = sys.argv[1]

candidates = hybrid_search(question)                    # top 20 (BM25 + vector + RRF)
best_chunks = rerank(question, candidates, top_k=5)     # OpenAI scores them, keep best 5
result = answer_question(question, best_chunks)         # grounded answer + citations

print("Status:", result["status"], "| confidence:", round(result["confidence"], 2))
print("Answer:", result["answer"] or result["clarifying_question"])
for c in result["citations"]:
    print("  source:", c["doc_id"], "v" + str(c["version"]), "-", c["section"])