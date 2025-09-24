from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from app.utils.file_parsers import extract_text_from_file
from app.core.chunker import chunk_text
from app.core.vector_store import FaissVectorStore
import os

router = APIRouter()
# initialize vector store on import (simple)
VSTORE = FaissVectorStore(os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
                         index_dir=os.getenv("INDEX_DIR", "./indexes"))

@router.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    indexed = 0
    for f in files:
        content = await f.read()
        text = extract_text_from_file(f.filename, content)
        if not text or text.strip() == "":
            continue
        chunks = chunk_text(text)
        metadatas = []
        for i, c in enumerate(chunks):
            metadatas.append({"source": f.filename, "chunk": i})
        VSTORE.add(chunks, metadatas)
        indexed += len(chunks)
    return {"indexed_chunks": indexed}
