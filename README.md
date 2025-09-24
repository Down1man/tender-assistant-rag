# Tender Assistant — RAG FastAPI

A minimal, ready-to-run example of a backend implementing a Retrieval-Augmented Generation (RAG)
pipeline for tender / procurement documents.

## What is included

- FastAPI backend with endpoints for document ingestion and question answering.
- Document parsing for PDF, DOCX and TXT.
- Simple chunking and embeddings using `sentence-transformers`.
- FAISS vector index for retrieval.
- A simple LLM client wrapper that calls an OpenAI-compatible API (replace with your provider).
- Dockerfile and `.env.example`.

## Quickstart (local)

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and fill in your keys:

```
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
INDEX_DIR=./indexes
```

3. Run the app:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

4. Endpoints

- `POST /ingest/upload` — multipart file upload (pdf/docx/txt). Indexes and persists vectors.
- `POST /query` — JSON `{ "question": "...", "top_k": 5 }` returns an answer and retrieved contexts.

## Docker

```bash
docker build -t tender-assistant-rag .
docker run --env-file .env -p 8000:8000 tender-assistant-rag
```

## Notes

- This is a minimal example intended for demonstration and learning. For production:
  - Use a managed vector DB (Qdrant / Weaviate) instead of FAISS on disk.
  - Add authentication, logging, monitoring and secure secrets storage.
  - Use batching and async inference for throughput.
