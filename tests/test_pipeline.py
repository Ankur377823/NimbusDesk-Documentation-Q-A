# tests/test_pipeline.py  -  run from the project root:  python -m pytest tests -v
#
# The setup (dummy OpenAI key, fake embeddings, throw-away index) lives in conftest.py.
# Nothing here calls the real OpenAI or touches data/index.
import json
import os
import pickle
import types

import chromadb
import pytest
from fastapi.testclient import TestClient

import rag.generation.answerer as answerer
import rag.indexing.indexer as indexer
import rag.retrieval.hybrid as hybrid
import rag.retrieval.reranker as reranker
from api.main import app
from rag.ingestion.chunker import chunk_document
from rag.ingestion.loaders import load_directory, load_file

TEST_INDEX = os.environ["INDEX_DIR"]
api = TestClient(app)


def fake_openai(reply):
    """A pretend OpenAI client. `reply` is a dict, or a function(kwargs) -> dict.
    It records every call in client.calls, so tests can check what was sent."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        data = reply(kwargs) if callable(reply) else reply
        message = types.SimpleNamespace(content=json.dumps(data))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    client.calls = calls
    return client


def make_chunk(n, score=None):
    """A small hand-made chunk, for tests that do not need the real documents."""
    chunk = {"chunk_id": f"DOC::{n}", "doc_id": "DOC", "title": "doc", "source": "doc.md",
             "section": f"Section {n}", "page": None,
             "version": "1.0", "last_updated": "2026-01-01", "text": f"passage number {n}"}
    if score is not None:
        chunk["rerank_score"] = score
    return chunk


@pytest.fixture(scope="module")
def docs():
    return load_directory("tests/fixtures/raw")


@pytest.fixture(scope="module")
def all_chunks(docs):
    return [c for d in docs for c in chunk_document(d)]


# ---------------------------------------------------------------
# 1) Loaders
# ---------------------------------------------------------------
def test_load_directory_finds_every_document(docs):
    assert len(docs) == 9
    assert len({d["doc_id"] for d in docs}) == 9          # every doc id is different


def test_markdown_metadata_is_extracted():
    doc = load_file("tests/fixtures/raw/01_account_access_guide.md")
    assert doc["doc_id"] == "KB-ACC-001"
    assert doc["version"] == "3.1"
    assert doc["last_updated"] == "2026-03-10"
    assert doc["title"] == "01_account_access_guide"


def test_release_date_counts_as_last_updated():
    doc = load_file("tests/fixtures/raw/04_release_notes_v3.2.md")
    assert doc["version"] == "3.2"
    assert doc["last_updated"] == "2026-01-20"


def test_pdf_keeps_page_numbers():
    doc = load_file("tests/fixtures/raw/06_security_policy_v2.pdf")
    assert [page for page, _ in doc["pages"]] == [1, 2]
    assert doc["doc_id"] == "KB-SEC-006"


def test_html_headings_become_markdown_headings():
    doc = load_file("tests/fixtures/raw/08_support_article_sso.html")
    text = doc["pages"][0][1]
    assert "# " in text
    assert "<h1" not in text and "<p>" not in text        # the tags are gone


def test_file_without_metadata_falls_back_to_file_name(tmp_path):
    path = tmp_path / "plain_notes.txt"
    path.write_text("Just some notes with no id.", encoding="utf-8")
    doc = load_file(path)
    assert doc["doc_id"] == "plain_notes"
    assert doc["version"] is None
    assert doc["last_updated"] is None


def test_unsupported_file_type_is_rejected(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")
    with pytest.raises(KeyError):
        load_file(path)


def test_load_directory_skips_unsupported_files(tmp_path):
    (tmp_path / "keep.md").write_text("# Title\nhello", encoding="utf-8")
    (tmp_path / "skip.csv").write_text("a,b", encoding="utf-8")
    assert [d["title"] for d in load_directory(tmp_path)] == ["keep"]


# ---------------------------------------------------------------
# 2) Chunker
# ---------------------------------------------------------------
def test_chunk_ids_are_unique(all_chunks):
    ids = [c["chunk_id"] for c in all_chunks]
    assert len(ids) == len(set(ids))


def test_chunks_are_never_longer_than_500_characters(all_chunks):
    assert all(0 < len(c["text"]) <= 500 for c in all_chunks)


def test_chunks_copy_the_document_metadata():
    doc = load_file("tests/fixtures/raw/01_account_access_guide.md")
    for chunk in chunk_document(doc):
        assert chunk["chunk_id"].startswith("KB-ACC-001::")
        assert chunk["doc_id"] == "KB-ACC-001"
        assert chunk["version"] == "3.1"
        assert chunk["last_updated"] == "2026-03-10"
        assert chunk["title"] == "01_account_access_guide"
        assert chunk["source"] == "01_account_access_guide.md"


def test_chunks_are_split_at_headings():
    doc = load_file("tests/fixtures/raw/01_account_access_guide.md")
    sections = [c["section"] for c in chunk_document(doc)]
    assert "2. Password rules" in sections
    assert "3. Resetting a password" in sections


def test_pdf_chunks_remember_their_page():
    doc = load_file("tests/fixtures/raw/06_security_policy_v2.pdf")
    assert {c["page"] for c in chunk_document(doc)} == {1, 2}


def test_long_section_is_split_into_several_chunks():
    doc = {"doc_id": "LONG", "title": "long", "source": "long.md", "version": None, "last_updated": None,
           "pages": [(None, "# Big section\n" + "word " * 400)]}
    chunks = chunk_document(doc)
    assert len(chunks) > 1
    assert all(c["section"] == "Big section" for c in chunks)
    assert [c["chunk_id"] for c in chunks] == [f"LONG::{i}" for i in range(len(chunks))]


def test_all_caps_lines_in_text_files_are_headings():
    doc = load_file("tests/fixtures/raw/03_usage_limits_v3.0.txt")
    sections = [c["section"] for c in chunk_document(doc)]
    assert "API RATE LIMITS" in sections
    assert "WEBHOOKS" in sections


def test_numbered_lines_in_pdfs_are_headings():
    doc = load_file("tests/fixtures/raw/06_security_policy_v2.pdf")
    sections = [c["section"] for c in chunk_document(doc)]
    assert "1. Password reset" in sections
    assert "4. Incident response" in sections


def test_numbered_list_in_markdown_is_not_a_heading():
    doc = {"doc_id": "MD", "title": "md", "source": "md.md", "version": None, "last_updated": None,
           "pages": [(None, "# Setup\n1. Open Settings\n2. Click Save")]}
    assert [c["section"] for c in chunk_document(doc)] == ["Setup"]


def test_text_without_headings_has_empty_section():
    doc = {"doc_id": "PLAIN", "title": "plain", "source": "plain.txt", "version": None, "last_updated": None,
           "pages": [(None, "no headings here")]}
    assert chunk_document(doc)[0]["section"] == ""


# ---------------------------------------------------------------
# 3) Indexer
# ---------------------------------------------------------------
def test_tokenize_lowercases_and_drops_punctuation():
    assert indexer.tokenize("Reset your PASSWORD, please!") == ["reset", "your", "password", "please"]


def test_bm25_file_holds_every_chunk(all_chunks):
    with open(f"{TEST_INDEX}/bm25.pkl", "rb") as f:
        saved = pickle.load(f)
    assert [c["chunk_id"] for c in saved["chunks"]] == [c["chunk_id"] for c in all_chunks]


def test_vector_index_holds_every_chunk(all_chunks):
    assert hybrid.collection.count() == len(all_chunks)


def test_vector_index_metadata_has_no_none_values():
    stored = hybrid.collection.get(include=["metadatas"])
    assert all(value is not None for meta in stored["metadatas"] for value in meta.values())


def test_rebuilding_the_index_replaces_the_old_one(tmp_path):
    folder = str(tmp_path)
    indexer.build_indexes([make_chunk(1), make_chunk(2)], index_dir=folder)
    indexer.build_indexes([make_chunk(3)], index_dir=folder)
    collection = chromadb.PersistentClient(path=folder).get_collection("chunks")
    assert collection.get()["ids"] == ["DOC::3"]


# ---------------------------------------------------------------
# 4) Hybrid retrieval
# ---------------------------------------------------------------
def test_bm25_finds_the_documents_that_mention_a_word():
    doc_ids = {i.split("::")[0] for i in hybrid.bm25_search("webhook")}
    assert {"KB-LIM-003", "KB-REL-004"} <= doc_ids


def test_bm25_returns_nothing_for_unknown_words():
    assert hybrid.bm25_search("zzzqqqxxx") == []


def test_bm25_respects_k():
    assert len(hybrid.bm25_search("plan", k=3)) <= 3


def test_vector_search_returns_known_chunk_ids():
    ids = hybrid.vector_search("How do I reset my password?", k=5)
    assert len(ids) == 5
    assert all(i in hybrid.chunk_by_id for i in ids)


def test_rrf_prefers_chunks_found_by_both_searches():
    assert hybrid.rrf([["A", "B"], ["C", "A"]])[0] == "A"


def test_rrf_handles_empty_lists():
    assert hybrid.rrf([[], []]) == []
    assert hybrid.rrf([["A", "B"], []]) == ["A", "B"]


def test_hybrid_search_returns_whole_chunks_without_duplicates():
    results = hybrid.hybrid_search("What are the API rate limits?", top_k=8)
    ids = [c["chunk_id"] for c in results]
    assert 0 < len(results) <= 8
    assert len(ids) == len(set(ids))
    assert all({"chunk_id", "doc_id", "section", "text"} <= set(c) for c in results)


def test_hybrid_search_finds_the_password_reset_section():
    results = hybrid.hybrid_search("How do I reset my password?", top_k=5)
    assert "KB-ACC-001" in {c["doc_id"] for c in results}


def test_hybrid_search_finds_both_versions_of_the_rate_limits():
    # v3.0 says 1,000 per minute for Pro, the v3.2 release notes say 2,000: both must be retrieved
    results = hybrid.hybrid_search("API rate limits requests per minute Pro plan", top_k=10)
    assert {"KB-LIM-003", "KB-REL-004"} <= {c["doc_id"] for c in results}


# ---------------------------------------------------------------
# 5) Reranker (the LLM is faked)
# ---------------------------------------------------------------
def test_rerank_sorts_by_score_and_keeps_top_k(monkeypatch):
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [2, 9, 5]}))
    result = reranker.rerank("q", [make_chunk(0), make_chunk(1), make_chunk(2)], top_k=2)
    assert [c["chunk_id"] for c in result] == ["DOC::1", "DOC::2"]
    assert [c["rerank_score"] for c in result] == [9, 5]


def test_rerank_gives_zero_to_chunks_the_llm_forgot(monkeypatch):
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [7]}))
    result = reranker.rerank("q", [make_chunk(0), make_chunk(1), make_chunk(2)])
    assert [c["rerank_score"] for c in result] == [7, 0, 0]


def test_rerank_ignores_extra_scores(monkeypatch):
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [1, 8, 10, 10, 10]}))
    result = reranker.rerank("q", [make_chunk(0), make_chunk(1)])
    assert [c["chunk_id"] for c in result] == ["DOC::1", "DOC::0"]


def test_rerank_does_not_change_the_input_chunks(monkeypatch):
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [3]}))
    chunk = make_chunk(0)
    reranker.rerank("q", [chunk])
    assert "rerank_score" not in chunk


def test_rerank_sends_the_question_and_numbered_passages(monkeypatch):
    client = fake_openai({"scores": [1, 1]})
    monkeypatch.setattr(reranker, "client", client)
    reranker.rerank("What is the refund window?", [make_chunk(0), make_chunk(1)])
    call = client.calls[0]
    prompt = call["messages"][0]["content"]
    assert "What is the refund window?" in prompt
    assert "[0] passage number 0" in prompt and "[1] passage number 1" in prompt
    assert call["temperature"] == 0
    assert call["response_format"] == {"type": "json_object"}


# ---------------------------------------------------------------
# 6) Answerer (the LLM is faked)
# ---------------------------------------------------------------
def test_no_chunks_means_not_found_without_calling_the_llm(monkeypatch):
    client = fake_openai({"status": "answered"})
    monkeypatch.setattr(answerer, "client", client)
    result = answerer.answer_question("q", [])
    assert result["status"] == "not_found"
    assert result["citations"] == [] and result["confidence"] == 0.0
    assert client.calls == []


def test_weak_evidence_means_not_found_without_calling_the_llm(monkeypatch):
    client = fake_openai({"status": "answered"})
    monkeypatch.setattr(answerer, "client", client)
    result = answerer.answer_question("q", [make_chunk(0, score=answerer.MIN_SCORE - 1)])
    assert result["status"] == "not_found"
    assert client.calls == []


def test_score_exactly_at_the_minimum_is_answered(monkeypatch):
    client = fake_openai({"status": "answered", "answer": "yes", "used": [0]})
    monkeypatch.setattr(answerer, "client", client)
    result = answerer.answer_question("q", [make_chunk(0, score=answerer.MIN_SCORE)])
    assert result["status"] == "answered"
    assert len(client.calls) == 1


def test_answer_has_citations_for_the_passages_used(monkeypatch):
    monkeypatch.setattr(answerer, "client",
                        fake_openai({"status": "answered", "answer": "It is 42.", "used": [1]}))
    chunks = [make_chunk(0, score=9), make_chunk(1, score=6)]
    result = answerer.answer_question("q", chunks)
    assert result["status"] == "answered"
    assert result["answer"] == "It is 42."
    assert result["confidence"] == 0.9
    assert result["citations"] == [{
        "number": 1, "title": "doc", "source": "doc.md",
        "chunk_id": "DOC::1", "doc_id": "DOC", "section": "Section 1", "page": None,
        "version": "1.0", "last_updated": "2026-01-01", "excerpt": "passage number 1",
    }]


def test_conflict_cites_every_version(monkeypatch):
    monkeypatch.setattr(answerer, "client",
                        fake_openai({"status": "conflict", "answer": "v3.0 says A, v3.2 says B.", "used": [0, 1]}))
    result = answerer.answer_question("q", [make_chunk(0, score=8), make_chunk(1, score=8)])
    assert result["status"] == "conflict"
    assert [c["chunk_id"] for c in result["citations"]] == ["DOC::0", "DOC::1"]


def test_invalid_passage_numbers_are_ignored(monkeypatch):
    monkeypatch.setattr(answerer, "client",
                        fake_openai({"status": "answered", "answer": "x", "used": [0, 7, -1, "1", None]}))
    result = answerer.answer_question("q", [make_chunk(0, score=8), make_chunk(1, score=5)])
    assert [c["chunk_id"] for c in result["citations"]] == ["DOC::0"]


def test_clarification_has_a_question_and_no_citations(monkeypatch):
    monkeypatch.setattr(answerer, "client", fake_openai(
        {"status": "needs_clarification", "clarifying_question": "Which plan?", "used": [0]}))
    result = answerer.answer_question("limits?", [make_chunk(0, score=6)])
    assert result["status"] == "needs_clarification"
    assert result["clarifying_question"] == "Which plan?"
    assert result["citations"] == []


def test_llm_not_found_has_no_citations(monkeypatch):
    monkeypatch.setattr(answerer, "client",
                        fake_openai({"status": "not_found", "answer": "Not in the documents.", "used": [0]}))
    result = answerer.answer_question("q", [make_chunk(0, score=6)])
    assert result["status"] == "not_found"
    assert result["citations"] == []


def test_reply_without_status_is_treated_as_not_found(monkeypatch):
    monkeypatch.setattr(answerer, "client", fake_openai({"answer": "hmm"}))
    result = answerer.answer_question("q", [make_chunk(0, score=6)])
    assert result["status"] == "not_found"
    assert result["citations"] == []


def test_llm_sees_the_question_and_each_passage_with_its_version(monkeypatch):
    client = fake_openai({"status": "answered", "answer": "x", "used": []})
    monkeypatch.setattr(answerer, "client", client)
    answerer.answer_question("What changed?", [make_chunk(0, score=9)])
    system, user = client.calls[0]["messages"]
    assert system == {"role": "system", "content": answerer.SYSTEM_PROMPT}
    assert "square brackets" in answerer.SYSTEM_PROMPT        # the LLM is told to mark each claim
    assert "Question: What changed?" in user["content"]
    assert "[0] (doc DOC, version 1.0, updated 2026-01-01, section: Section 0)" in user["content"]
    assert "passage number 0" in user["content"]


# ---------------------------------------------------------------
# 7) API, end to end (real retrieval on the test index, faked LLM)
# ---------------------------------------------------------------
def test_health():
    response = api.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_returns_a_grounded_answer(monkeypatch):
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [9, 3]}))
    monkeypatch.setattr(answerer, "client", fake_openai(
        {"status": "answered", "answer": "Use the Forgot password link.", "used": [0]}))

    response = api.post("/ask", json={"question": "How do I reset my password?"})
    body = response.json()

    assert response.status_code == 200
    assert body["status"] == "answered"
    assert body["answer"] == "Use the Forgot password link."
    assert body["confidence"] == 0.9
    assert len(body["citations"]) == 1
    cited = body["citations"][0]
    assert cited["number"] == 0 and cited["source"] and cited["title"]
    assert cited["chunk_id"] in hybrid.chunk_by_id                      # a real chunk from the index
    assert cited["excerpt"] == hybrid.chunk_by_id[cited["chunk_id"]]["text"]


def test_ask_says_not_found_when_nothing_is_relevant(monkeypatch):
    answer_client = fake_openai({"status": "answered", "answer": "should not be used"})
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [1, 0, 2]}))
    monkeypatch.setattr(answerer, "client", answer_client)

    body = api.post("/ask", json={"question": "What is the capital of France?"}).json()

    assert body["status"] == "not_found"
    assert body["citations"] == []
    assert body["confidence"] == 0.0
    assert answer_client.calls == []                                    # the answer LLM was never asked


def test_ask_reports_a_conflict_between_versions(monkeypatch):
    monkeypatch.setattr(reranker, "client", fake_openai({"scores": [9, 9]}))
    monkeypatch.setattr(answerer, "client", fake_openai(
        {"status": "conflict", "answer": "v3.0: 1,000/min. v3.2: 2,000/min.", "used": [0, 1]}))

    body = api.post("/ask", json={"question": "What is the Pro plan API rate limit?"}).json()

    assert body["status"] == "conflict"
    assert len(body["citations"]) == 2


def test_ask_without_a_question_is_rejected():
    assert api.post("/ask", json={}).status_code == 422
    assert api.post("/ask", json={"question": 123}).status_code == 422
