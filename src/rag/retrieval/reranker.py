# src/rag/retrieval/reranker.py
import json

from openai import OpenAI

client = OpenAI()  # reads OPENAI_API_KEY from your environment
LLM_MODEL = "gpt-4o-mini"


def rerank(question, chunks, top_k=5):
    """Ask the LLM to score every chunk from 0 to 10, then keep the best top_k."""
    passages = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks))
    prompt = f"""Question: {question}

Rate how well each passage helps answer the question:
0 = irrelevant, 10 = directly answers it.
Return JSON like {{"scores": [7, 0, 3]}} with exactly one score per passage, in order.

Passages:
{passages}"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    scores = json.loads(response.choices[0].message.content)["scores"]
    scores = (scores + [0] * len(chunks))[:len(chunks)]  # safety: always one score per chunk

    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    return [dict(chunk, rerank_score=score) for chunk, score in ranked[:top_k]]