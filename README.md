# NimbusDesk Documentation Q&A (Employee RAG)

Ask questions about a set of company documents and get answers that come **only** from those
documents, with the sources shown. When the documents disagree, the app says so instead of
quietly picking one. When the answer is not in the documents, it says "not found".

It has a FastAPI backend, a Streamlit chat UI, and you can add new documents from the UI.

## How it works

```
question
   │
   ▼
hybrid search ── keyword search (BM25) + meaning search (OpenAI embeddings in Chroma),
   │             merged with Reciprocal Rank Fusion → top 20 chunks
   ▼
rerank ───────── gpt-4o-mini scores each chunk 0–10 → best 5
   │
   ▼
answer ───────── gpt-4o-mini answers using only those 5 chunks
                 → status, answer, citations, confidence
```

Every answer has one of four statuses:

| Status | Meaning |
|---|---|
| `answered` | The documents answer the question. |
| `conflict` | The documents disagree (for example two versions give different values). Both are shown. |
| `needs_clarification` | The question is too vague; the app asks a follow-up question. |
| `not_found` | The documents do not contain the answer. If the best chunk scores below 4/10, the app refuses without asking the LLM. |

## Project layout

```
src/rag/ingestion/     loaders.py (read pdf/md/txt/html), chunker.py (split into ≤500-char chunks)
src/rag/indexing/      indexer.py (build the indexes, add one document)
src/rag/retrieval/     hybrid.py (BM25 + vector + RRF), reranker.py (LLM scoring)
src/rag/generation/    answerer.py (grounded answer + citations)
src/api/main.py        FastAPI app: /health, /ask, /upload
ui/app.py              Streamlit chat UI
scripts/               ingest.py, ask.py, run_eval.py
tests/                 63 automated tests (no OpenAI calls)
data/raw/              your documents
data/index/            built indexes (created by ingest, not in git)
data/eval/             evaluation questions and results
```

## Setup

Needs Python 3.11 and an OpenAI API key.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a file named `.env` in the project root:

```
OPENAI_API_KEY=sk-...
```

> **Windows note:** if Smart App Control is on, it blocks the newest builds of `grpcio` and
> `mmh3` ("An Application Control policy has blocked this file"). `requirements.txt` pins
> versions that are allowed. For the same reason use `python -m pip ...`, not `pip ...`.

## Run it

**1. Build the indexes** (once, and again whenever you change files in `data/raw` by hand).
This sends the document text to OpenAI to create embeddings.

```powershell
python -m scripts.ingest
```

**2. Start the API**

```powershell
python -m uvicorn api.main:app --app-dir src
```

**3. Start the UI** (in a second terminal), then open http://localhost:8501

```powershell
python -m streamlit run ui/app.py
```

You can also ask one question from the terminal, without the API or UI:

```powershell
python scripts/ask.py "How long is a password reset link valid?"
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Returns `{"status": "ok"}`. |
| POST | `/ask` | Body `{"question": "..."}`. Returns `status`, `answer`, `citations`, `confidence`, `clarifying_question`. |
| POST | `/upload` | Form upload with a `file` field. Adds one document to the knowledge base. |

Interactive docs are at http://localhost:8000/docs while the API is running.

## Adding documents

Use **Add a document** in the UI sidebar, or call `POST /upload`.

- Allowed types: `.pdf`, `.md`, `.txt`, `.html`, up to 20 MB.
- Only the new document is embedded; the API picks it up without a restart.
- The file is saved in `data/raw`.
- Uploading a document with the same id as an existing one **replaces** it. The id is the
  first `KB-XXX-000` pattern found in the text, or the file name if there is none.
- Scanned PDFs (images with no text) are rejected.

## Settings

All optional, set as environment variables:

| Variable | Default | Used by | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | – (required) | API, scripts | Your OpenAI key. Read from `.env`. |
| `INDEX_DIR` | `data/index` | API | Where the indexes are loaded from. |
| `RAW_DIR` | `data/raw` | API | Where uploaded files are saved. |
| `API_URL` | `http://127.0.0.1:8000` | UI | Where the UI finds the API. |
| `APP_PASSWORD` | empty | UI | If set, the UI asks for this password before showing anything. |

## Tests

```powershell
python -m pytest tests -v
```

The tests use a fake OpenAI client, fake embeddings, a temporary index and their own copy of
the sample documents (`tests/fixtures/raw`). They cost nothing and never touch `data/`.
They check the pipeline's logic, not the quality of the LLM's answers; use the evaluation
below for that.

## Evaluation

```powershell
python scripts/run_eval.py
```

Runs the questions in `data/eval/eval_questions.csv` against the real pipeline (this calls
OpenAI), compares BM25 only, vector only, hybrid, and hybrid + rerank, and writes
`data/eval/eval_results.csv`.

## Docker

```powershell
docker compose up -d --build
```

This starts the API on port 8000 and the UI on port 8501. The `data` folder is mounted from
your machine, so documents and indexes survive restarts. Build the index first if
`data/index` does not exist:

```powershell
docker compose run --rm api python -m scripts.ingest
```

## Things to know before deploying

- **Run one API process.** The indexes are held in memory and reloaded after an upload, so
  do not add `--workers`.
- **The API has no login.** Do not expose port 8000 to the internet; publish only the UI and
  set `APP_PASSWORD`.
- **Keep `data/` on a real disk.** Chroma uses SQLite, which is unreliable on network file
  shares.
- **Never commit `.env`.** It is already in `.gitignore`.
