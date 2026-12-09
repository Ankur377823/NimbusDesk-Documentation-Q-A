# tests/test_upload.py  -  uploading a new document through POST /upload
#
# Every test gets its own tiny index and its own "raw" folder (see the fixture below),
# so nothing here changes data/raw, data/index, or the index the other tests use.
import pickle

import chromadb
import pytest
from fastapi.testclient import TestClient

import api.main as main
import rag.indexing.indexer as indexer
import rag.retrieval.hybrid as hybrid

api = TestClient(main.app)

NEW_DOC = b"""# Vacation Policy
Document ID: KB-VAC-010 | Version 1.0 | Last updated: 2026-05-01

## Annual leave
Every employee gets 24 days of zebra-approved annual leave per year.
"""


@pytest.fixture(autouse=True)
def small_index(tmp_path, monkeypatch):
    index_dir, raw_dir = tmp_path / "index", tmp_path / "raw"
    index_dir.mkdir()
    indexer.build_indexes([{
        "chunk_id": "KB-OLD-001::0", "doc_id": "KB-OLD-001", "section": "Intro", "page": None,
        "version": "1.0", "last_updated": "2025-01-01", "text": "The office opens at nine.",
    }], index_dir=str(index_dir))

    monkeypatch.setattr(hybrid, "INDEX_DIR", str(index_dir))
    monkeypatch.setattr(main, "RAW_DIR", str(raw_dir))
    hybrid.load_indexes()
    yield raw_dir
    monkeypatch.undo()
    hybrid.load_indexes()          # put the shared test index back for the other test files


def upload(name, content):
    return api.post("/upload", files={"file": (name, content, "application/octet-stream")})


def test_upload_reports_what_was_indexed():
    response = upload("vacation_policy.md", NEW_DOC)
    body = response.json()
    assert response.status_code == 200
    assert body["filename"] == "vacation_policy.md"
    assert body["doc_id"] == "KB-VAC-010"
    assert body["version"] == "1.0"
    assert body["last_updated"] == "2026-05-01"
    assert body["chunks"] >= 1


def test_uploaded_document_is_searchable_straight_away():
    assert hybrid.bm25_search("zebra") == []
    upload("vacation_policy.md", NEW_DOC)
    assert hybrid.bm25_search("zebra")[0].startswith("KB-VAC-010::")
    assert "KB-VAC-010" in {c["doc_id"] for c in hybrid.hybrid_search("How many days of annual leave?")}


def test_upload_keeps_the_existing_documents():
    upload("vacation_policy.md", NEW_DOC)
    assert "KB-OLD-001::0" in hybrid.chunk_by_id
    assert hybrid.bm25_search("office") == ["KB-OLD-001::0"]


def test_upload_embeds_only_the_new_chunks(monkeypatch):
    embedded = []
    real_embed = indexer.embed
    monkeypatch.setattr(indexer, "embed", lambda texts: embedded.extend(texts) or real_embed(texts))
    upload("vacation_policy.md", NEW_DOC)
    assert embedded and all("office" not in text for text in embedded)


def test_upload_saves_the_file_in_the_raw_folder(small_index):
    upload("vacation_policy.md", NEW_DOC)
    assert (small_index / "vacation_policy.md").read_bytes() == NEW_DOC


def test_both_indexes_on_disk_hold_the_new_document():
    count = upload("vacation_policy.md", NEW_DOC).json()["chunks"]
    with open(f"{hybrid.INDEX_DIR}/bm25.pkl", "rb") as f:
        saved = pickle.load(f)["chunks"]
    collection = chromadb.PersistentClient(path=hybrid.INDEX_DIR).get_collection("chunks")
    assert len(saved) == 1 + count
    assert collection.count() == 1 + count


def test_uploading_the_same_document_again_replaces_it():
    upload("vacation_policy.md", NEW_DOC)
    upload("vacation_policy.md", NEW_DOC.replace(b"24 days", b"30 days"))
    vacation = [c for c in hybrid.chunks if c["doc_id"] == "KB-VAC-010"]
    text = " ".join(c["text"] for c in vacation)
    assert "30 days" in text and "24 days" not in text
    assert hybrid.collection.count() == len(hybrid.chunks)      # no duplicates left behind


def test_unsupported_file_type_is_rejected(small_index):
    response = upload("numbers.csv", b"a,b\n1,2")
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
    assert not small_index.exists()                              # nothing was saved


def test_empty_file_is_rejected_and_not_saved(small_index):
    response = upload("empty.txt", b"")
    assert response.status_code == 400
    assert "No text found" in response.json()["detail"]
    assert not (small_index / "empty.txt").exists()
    assert len(hybrid.chunks) == 1                               # index unchanged


def test_broken_pdf_is_rejected_and_not_saved(small_index):
    response = upload("broken.pdf", b"this is not really a pdf")
    assert response.status_code == 400
    assert not (small_index / "broken.pdf").exists()
    assert len(hybrid.chunks) == 1


def test_file_name_cannot_escape_the_raw_folder(small_index):
    response = upload("../../outside.md", NEW_DOC)
    assert response.status_code == 200
    assert response.json()["filename"] == "outside.md"
    assert (small_index / "outside.md").exists()
    assert not (small_index.parent.parent / "outside.md").exists()


def test_too_large_file_is_rejected(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    assert upload("big.txt", b"more than ten bytes").status_code == 413


def test_upload_without_a_file_is_rejected():
    assert api.post("/upload").status_code == 422
