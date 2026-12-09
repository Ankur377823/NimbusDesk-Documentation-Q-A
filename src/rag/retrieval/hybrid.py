import os
import pickle

import chromadb

from rag.indexing.indexer import embed, tokenize

# The tests set INDEX_DIR to a throw-away folder; normally it is data/index
INDEX_DIR = os.environ.get("INDEX_DIR", "data/index")



def load_indexes():
    """Read both indexes from disk into memory."""
    global bm25, chunks, collection, chunk_by_id
    with open(f"{INDEX_DIR}/bm25.pkl", "rb") as f:
        data = pickle.load(f)
    bm25, chunks = data["bm25"], data["chunks"]
    collection = chromadb.PersistentClient(path=INDEX_DIR).get_collection("chunks")
    chunk_by_id = {c["chunk_id"]: c for c in chunks}


# Load once when the app starts; the upload endpoint calls this again after adding a document
load_indexes()


def bm25_search(question, k=20):
    """Keyword search. Returns chunk ids, best first."""
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [chunks[i]["chunk_id"] for i in best if scores[i] > 0]


def vector_search(question, k=20):
    """Meaning-based search. Returns chunk ids, best first."""
    result = collection.query(query_embeddings=embed([question]), n_results=min(k, len(chunks)))
    return result["ids"][0]


def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion: each list gives a chunk 1/(k+rank) points."""
    scores = {}
    for ranking in rank_lists:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def hybrid_search(question, top_k=20):
    """BM25 + vector search, fused with RRF. Returns a list of chunks."""
    fused_ids = rrf([bm25_search(question), vector_search(question)])
    return [chunk_by_id[i] for i in fused_ids[:top_k]]