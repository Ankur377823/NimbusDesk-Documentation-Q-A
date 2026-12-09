# src/rag/generation/answerer.py
import json

from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from your environment
LLM_MODEL = "gpt-4o-mini"
MIN_SCORE = 4  # if the best chunk scores below this, we do not even try to answer

SYSTEM_PROMPT = """You answer questions using ONLY the numbered passages provided.
Never use outside knowledge.

Choose one status:
- "answered": the passages answer the question.
- "conflict": the passages disagree (different values or different versions).
  Describe each version in the answer, with version numbers and dates.
  Do not silently pick one.
- "needs_clarification": the question is too vague. Put a short question in "clarifying_question".
- "not_found": the passages do not contain the answer.

Reply in JSON:
{"status": "...", "answer": "...", "used": [passage numbers you relied on], "clarifying_question": "..."}"""


def answer_question(question, chunks):
    """chunks = output of rerank(): best first, each with a rerank_score."""
    # Step 1: weak evidence -> refuse without calling the LLM
    if not chunks or chunks[0]["rerank_score"] < MIN_SCORE:
        return {"status": "not_found", "answer": "No supporting information found in the documents.",
                "citations": [], "confidence": 0.0}

    # Step 2: show the LLM the passages, numbered, with their version and date
    passages = "\n\n".join(
        f"[{i}] (doc {c['doc_id']}, version {c['version']}, updated {c['last_updated']}, "
        f"section: {c['section']})\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{passages}"},
        ],
    )
    result = json.loads(response.choices[0].message.content)

    # Step 3: turn the passage numbers the LLM used into citations
    citations = []
    if result.get("status") in ("answered", "conflict"):
        for i in result.get("used", []):
            if isinstance(i, int) and 0 <= i < len(chunks):
                c = chunks[i]
                citations.append({
                    "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "section": c["section"],
                    "page": c["page"], "version": c["version"], "excerpt": c["text"],
                })

    return {
        "status": result.get("status", "not_found"),
        "answer": result.get("answer"),
        "clarifying_question": result.get("clarifying_question"),
        "citations": citations,
        "confidence": chunks[0]["rerank_score"] / 10,
    }