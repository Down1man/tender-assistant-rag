from fastapi import FastAPI
from app.routers import ingest, query
from pathlib import Path
import os

app = FastAPI(title="Tender Assistant — RAG")

app.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
app.include_router(query.router, prefix="/query", tags=["query"])

@app.on_event("startup")
async def startup_event():
    Path(os.getenv("INDEX_DIR", "./indexes")).mkdir(parents=True, exist_ok=True)

@app.get("/")
async def root():
    return {"status": "ok", "service": "Tender Assistant RAG"}
