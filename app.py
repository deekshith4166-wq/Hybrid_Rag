import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from rag_engine import HybridRAGEngine

app = FastAPI(title="Hybrid RAG Backend (Polite Mode)")

engine = HybridRAGEngine()


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    source: str


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF allowed")

    os.makedirs("uploads", exist_ok=True)
    path = os.path.join("uploads", file.filename)

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        engine.process_pdf(path)
        return {"status": "ready", "file": file.filename}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    if not engine.retriever:
        raise HTTPException(status_code=400, detail="Upload a PDF first")

    answer = engine.query(request.query)

    return QueryResponse(
        answer=answer,
        source=engine.processed_file or "unknown"
    )


@app.get("/status")
async def status():
    return {
        "ready": engine.retriever is not None,
        "file": engine.processed_file
    }