from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from indexing import getIndexingClient
from rag import RAGService

app = FastAPI(title="Async RAG Backend")

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services
indexing_service = getIndexingClient()
rag_service = RAGService()


# Health
@app.get("/health")
async def health():
    return {"status": "ok"}


# Indexing APIs
@app.post("/index/file")
async def index_file(file: UploadFile = File(...)):
    file_path = DATA_DIR / file.filename # type: ignore

    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    chunk_count = await indexing_service.index_file(file_path)

    return {
        "file": file.filename,
        "chunks_indexed": chunk_count,
    }


# RAG API
@app.post("/rag/ask")
async def ask_rag(query: str) -> Dict[str, Any]:
    try:
        response = await rag_service.ask(query)
        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Shutdown
@app.on_event("shutdown")
async def shutdown_event():
    await indexing_service.jina_client.close()
