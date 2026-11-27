# IOSA: Industrial Operations and Safety Assistant

An agent that answers refinery safety and operations questions from two sources:

- **Documents**: public safety reports and standards (OSHA, CSB, NIOSH), searched with FAISS.
- **Plant data**: a SQLite database of simulated refinery equipment, incidents, maintenance logs and sensor readings, queried with LLM-written SQL.

The agent decides which source fits the question, checks that what it retrieved is actually relevant, retries with a rewritten query if not, and refuses instead of guessing when it still can't find support.

This is a personal learning project. The plant data is simulated, not from a real site.

## How the agent works

Built with LangGraph. Each box is a node in `src/iosa/agent/nodes.py`, the wiring is in `graph.py`.

```
                 ┌──────────┐
   question ───► │  router  │  VECTOR / SQL / DIRECT
                 └────┬─────┘
        ┌─────────────┼──────────────┐
        ▼             ▼              ▼
   ┌─────────┐   ┌──────────┐   ┌─────────┐
   │retrieve │   │ sql_tool │   │ direct  │──► answer
   └────┬────┘   └────┬─────┘   └─────────┘
        ▼             │
   ┌─────────┐        │
   │  grade  │        │
   └────┬────┘        │
  relevant│ not relevant
        │   └─► rewrite ─► retrieve   (max 2 retries)
        │            └─► refuse       (after 2 retries)
        ▼             ▼
   ┌─────────────────────────────────────┐
   │ generate, with [Source n] citations │
   └─────────────────────────────────────┘
```

### Design decisions

- **Parent-child chunking.** Children (300 words) are embedded and searched, because small chunks match questions more precisely. The answer is generated from the parent (800 words), because the LLM needs more context than a small chunk gives. Results are deduplicated by parent.
- **Grade before generate.** The LLM checks whether the retrieved parents actually answer the question. This catches the common case where vector search returns something close in topic but not useful.
- **Rewrite then refuse.** If grading fails, the query is rewritten and searched again, up to two times. After that the agent refuses. For safety content a wrong answer is worse than no answer.
- **SQL tool is read-only at the database level.** The LLM writes the SQL, so the agent only runs queries that start with SELECT, and the SQLite connection is opened in read-only mode, so a DROP or DELETE fails even if it gets through.
- **Bedrock for models.** Amazon Nova Lite for chat and Titan Text Embeddings v2. The first version used Ollama locally, I moved to Bedrock so the container doesn't need a GPU or a local model server.

## Stack

Python 3.12, LangGraph, FAISS (`IndexFlatIP` with L2 normalisation, so scores are cosine similarity), AWS Bedrock, PyMuPDF with Tesseract OCR fallback for scanned pages, SQLite, FastAPI, Docker, GitHub Actions.

## Run it

You need Python 3.12, Tesseract, and AWS credentials with Bedrock access to the two models above.

```bash
# Tesseract (for scanned PDFs)
sudo apt install tesseract-ocr      # Ubuntu / WSL2
brew install tesseract              # macOS
# Windows: https://github.com/UB-Mannheim/tesseract/wiki

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Build the data (the `data/` folder is not in git, it is rebuilt from these steps):

```bash
python -m src.iosa.ingestion.downloader   # PDFs from config/sources.txt into data/raw
python -m src.iosa.ingestion.parser       # text per page into data/processed
python -m scripts.build_index             # chunk, embed, write data/index
python -m scripts.seed_db                 # create and fill data/refinery.db
```

Start the API:

```bash
uvicorn src.iosa.api.main:app --reload
```

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"query": "What were the main causes of the BP Texas City explosion?"}'
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
     -d '{"query": "Which pumps had the most incidents last year?"}'
```

The response includes the route taken, sources with page numbers, the SQL used (for SQL questions) and whether the agent refused.

### Docker

The image copies the built index and database, so run the data steps above first:

```bash
docker build -t iosa .
docker run -p 8000:8000 --env-file .env -v ~/.aws:/root/.aws:ro iosa
```

## Tests

```bash
PYTHONPATH=. pytest -v
```

The tests cover the agent nodes (with the LLM mocked), the database layer including the read-only guard, and the API. No AWS calls are made. GitHub Actions runs them on every push.

## Limitations

- No retrieval evaluation set yet, so I can't put numbers on retrieval quality.
- Search is vector only. Exact terms like equipment tags would benefit from adding BM25 keyword search.
- The router and grader each rely on one LLM call returning one word. An unexpected router reply falls back to the direct path, and an error falls back to vector search.
- No auth on the API.
- The plant database is simulated.
