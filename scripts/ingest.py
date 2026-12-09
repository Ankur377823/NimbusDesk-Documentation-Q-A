# scripts/ingest.py  -  run: python scripts/ingest.py
import sys
sys.path.insert(0, "src")

from rag.ingestion.loaders import load_directory
from rag.ingestion.chunker import chunk_document
from rag.indexing.indexer import build_indexes

chunks = []
for doc in load_directory("data/raw"):
    chunks += chunk_document(doc)

build_indexes(chunks)