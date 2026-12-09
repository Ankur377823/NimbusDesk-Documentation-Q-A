# src/rag/indexing/indexer.py
import pickle
import re

import chromadb
from openai import OpenAI
from rank_bm25 import BM25Okapi

EMBED_MODEL = "text-embedding-3-small"
client = OpenAI()  # reads OPENAI_API_KEY from your environment


def embed(texts):
    """Turn a list of strings into a list of vectors (sent in batches of 100)."""
    vectors = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        vectors += [item.embedding for item in response.data]
    return vectors


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def add_to_chroma(collection, chunks):
    texts = [c["text"] for c in chunks]
    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=texts,
        embeddings=embed(texts),
        # Chroma does not accept None values in metadata
        metadatas=[{k: ("" if v is None else v) for k, v in c.items() if k != "text"} for c in chunks],
    )


def save_bm25(chunks, index_dir):
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    with open(f"{index_dir}/bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": chunks}, f)


def build_indexes(chunks, index_dir="data/index"):
    """Build both indexes from scratch (used by scripts/ingest.py)."""
    # --- 1) vector index (Chroma) ---
    chroma = chromadb.PersistentClient(path=index_dir)
    try:
        chroma.delete_collection("chunks")
    except Exception:
        pass
    col = chroma.create_collection("chunks", metadata={"hnsw:space": "cosine"})
    add_to_chroma(col, chunks)

    # --- 2) keyword index (BM25) ---
    save_bm25(chunks, index_dir)

    print(f"Indexed {len(chunks)} chunks into {index_dir}")


def add_document(new_chunks, index_dir="data/index"):
    """Add ONE document's chunks to the existing indexes (used by the upload endpoint).
    Only the new chunks are embedded. If the document was indexed before
    (same doc_id), its old chunks are replaced."""
    doc_id = new_chunks[0]["doc_id"]

    # --- 1) vector index: remove the old copy of this document, add the new chunks ---
    col = chromadb.PersistentClient(path=index_dir).get_collection("chunks")
    col.delete(where={"doc_id": doc_id})
    add_to_chroma(col, new_chunks)

    # --- 2) keyword index: BM25 cannot be updated in place, so rebuild it (fast, no API call) ---
    with open(f"{index_dir}/bm25.pkl", "rb") as f:
        old_chunks = pickle.load(f)["chunks"]
    all_chunks = [c for c in old_chunks if c["doc_id"] != doc_id] + new_chunks
    save_bm25(all_chunks, index_dir)

    print(f"Added {len(new_chunks)} chunks for {doc_id} into {index_dir}")