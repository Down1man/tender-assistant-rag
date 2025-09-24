from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.core.vector_store import FaissVectorStore
from app.core.llm_client import generate_answer
import os

router = APIRouter()

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

VSTORE = FaissVectorStore(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
                         index_dir=os.getenv("INDEX_DIR", "./indexes"))

@router.post("")
async def query(req: QueryRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="question is required")
    results = VSTORE.search(req.question, top_k=req.top_k)
    contexts = [r[0].get("text", "") if isinstance(r[0], dict) else "" for r in results]
    # If stored metadata doesn't include full text, try to include a short representation
    # Here we assume we stored chunk texts implicitly; for minimal example we try to reconstruct
    # In production, store both vector + chunk text in metadata.
    contexts = []
    for md, score in results:
        # metadata expected to be {"source":..., "chunk":..., "text": "..."}
        contexts.append(md.get("text") or f"Source: {md.get('source')} chunk:{md.get('chunk')}")
    answer = generate_answer(req.question, contexts)
    return {"answer": answer, "retrieved": results}
