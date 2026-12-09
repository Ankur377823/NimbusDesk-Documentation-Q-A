# src/api/main.py
import os
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from rag.generation.answerer import answer_question
from rag.indexing.indexer import add_document
from rag.ingestion.chunker import chunk_document
from rag.ingestion.loaders import load_file
from rag.retrieval import hybrid
from rag.retrieval.hybrid import hybrid_search
from rag.retrieval.reranker import rerank

RAW_DIR = os.environ.get("RAW_DIR", "data/raw")   # uploaded files are kept here
ALLOWED_TYPES = {".pdf", ".html", ".md", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024               # 20 MB

app = FastAPI(title="NimbusDesk Documentation Q&A")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest):
    start = time.time()

    candidates = hybrid_search(request.question)                  # top 20 (BM25 + vector + RRF)
    best_chunks = rerank(request.question, candidates, top_k=5)   # LLM scores, keep best 5
    result = answer_question(request.question, best_chunks)       # grounded answer + citations

    # simple log line: what was asked, what happened, how long it took
    print(f"[ask] status={result['status']} confidence={result['confidence']:.2f} "
          f"time={time.time() - start:.1f}s question={request.question!r}")
    return result


@app.post("/upload")
def upload(file: UploadFile):
    """Add one new document to the knowledge base, without restarting the API."""
    # Path(...).name drops any folders, so a name like "..\\..\\evil.txt" cannot escape RAW_DIR
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in ALLOWED_TYPES:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_TYPES))}")

    content = file.file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is too large (limit is 20 MB).")

    # 1) read and chunk the file in a temporary folder first,
    #    so a broken file never lands in data/raw
    temp_dir = tempfile.mkdtemp()
    try:
        temp_path = Path(temp_dir) / filename
        temp_path.write_bytes(content)
        try:
            doc = load_file(temp_path)
            chunks = chunk_document(doc)
        except Exception:
            raise HTTPException(400, "Could not read this file. Is it a valid document?")
        if not chunks:
            raise HTTPException(400, "No text found in this file (scanned PDFs are not supported).")

        # 2) index it: embeds only the new chunks, then refresh what the API has in memory
        add_document(chunks, index_dir=hybrid.INDEX_DIR)
        hybrid.load_indexes()

        # 3) keep the file, so a full re-ingest (scripts/ingest.py) still includes it
        Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
        shutil.move(str(temp_path), str(Path(RAW_DIR) / filename))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"[upload] file={filename!r} doc_id={doc['doc_id']} chunks={len(chunks)}")
    return {"filename": filename, "doc_id": doc["doc_id"], "version": doc["version"],
            "last_updated": doc["last_updated"], "chunks": len(chunks)}
