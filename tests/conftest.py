# tests/conftest.py  -  pytest loads this file first, before any test file.
# It makes the tests safe to run: no real OpenAI calls, and no changes to data/index.
import hashlib
import os
import sys
import tempfile

sys.path.insert(0, "src")
os.environ["OPENAI_API_KEY"] = "test-key"   # dummy key: these tests never call the real OpenAI

import rag.indexing.indexer as indexer
from rag.ingestion.chunker import chunk_document
from rag.ingestion.loaders import load_directory


def fake_embed(texts):
    """Stand-in for OpenAI embeddings: the same word always gives the same numbers."""
    vectors = []
    for text in texts:
        v = [0.0] * 64
        for word in indexer.tokenize(text):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        length = sum(x * x for x in v) ** 0.5 or 1
        vectors.append([x / length for x in v])
    return vectors


# Build a throw-away index from data/raw, so the tests never touch your real data/index.
# This must happen BEFORE hybrid.py is imported, because hybrid.py loads the index on import.
indexer.embed = fake_embed
TEST_INDEX = tempfile.mkdtemp()
indexer.build_indexes(
    [c for d in load_directory("tests/fixtures/raw") for c in chunk_document(d)],
    index_dir=TEST_INDEX,
)
os.environ["INDEX_DIR"] = TEST_INDEX
