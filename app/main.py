"""
FastAPI service for Enterprise RAG Assistant
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import List, Optional
import shutil
from pathlib import Path

from app.retriever import query
from app.ingest import main as run_ingest
from app.ingest import VECTOR_DIR

app = FastAPI(
    title="Enterprise RAG Data Assistant",
    description="Ask questions over your enterprise documents",
    version="1.0.0",
)

DATA_DIR = Path("data/sample_docs")
DATA_DIR.mkdir(parents=True, exist_ok=True)

@app.on_event("startup")
def initialize_vectorstore():
    vectorstore = Path(VECTOR_DIR)
    if not vectorstore.exists() or not any(vectorstore.iterdir()):
        run_ingest()

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(4, ge=1, le=10)

class Source(BaseModel):
    source: str
    content_preview: str

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Source]
    num_sources: int

@app.get("/health")
def health():
    return {"status": "healthy", "service": "enterprise-rag-assistant"}

@app.post("/query", response_model=QueryResponse)
def ask_question(req: QueryRequest):
    try:
        result = query(req.question, top_k=req.top_k)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest")
def ingest_documents():
    """Re-run the full ingestion pipeline on documents in data/sample_docs/"""
    try:
        run_ingest()
        return {"status": "success", "message": "Documents ingested successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a single document and trigger re-ingestion"""
    if not file.filename:
        raise HTTPException(400, "No filename")

    dest = DATA_DIR / Path(file.filename).name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    # Re-ingest everything (simple approach)
    run_ingest()
    return {"status": "uploaded", "filename": file.filename}
