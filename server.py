import os
import shutil
import tempfile
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.document_loader import DocumentProcessor
from src.vector_store import DEFAULT_MIN_COSINE_SIMILARITY, VectorStoreManager
from src.rag_engine import AdvancedRAGEngine

load_dotenv()

app = FastAPI(title="PDF Q&A Engine")

# Global state for uploaded PDF document and vector store
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "pdf")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Global singleton RAG pipeline
global_vector_manager: Optional[VectorStoreManager] = None
global_rag_engine: Optional[AdvancedRAGEngine] = None
active_document_name: str = "None"


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4
    min_score: float = Field(
        default=DEFAULT_MIN_COSINE_SIMILARITY,
        ge=-1.0,
        le=1.0,
        description="Cosine cutoff for dense candidates; BM25 keyword candidates remain eligible.",
    )


def initialize_rag_from_dir():
    """Build or reload vector index from PDFs in data/pdf directory."""
    global global_vector_manager, global_rag_engine, active_document_name

    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    if not pdf_files:
        global_vector_manager = None
        global_rag_engine = None
        active_document_name = "None"
        return False

    processor = DocumentProcessor(chunk_size=800, chunk_overlap=150)
    documents = processor.load_directory(DATA_DIR)
    chunks = processor.split_documents(documents)

    vector_mgr = VectorStoreManager()
    vector_mgr.create_vector_store(chunks)

    rag = AdvancedRAGEngine(vector_manager=vector_mgr)

    global_vector_manager = vector_mgr
    global_rag_engine = rag
    active_document_name = ", ".join(pdf_files)
    return True


# Auto-initialize vector store on startup if PDFs exist
@app.on_event("startup")
def startup_event():
    initialize_rag_from_dir()


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a new PDF document and re-index the vector database."""
    global active_document_name
    
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join(DATA_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    success = initialize_rag_from_dir()
    if not success:
        raise HTTPException(status_code=500, detail="Failed to process uploaded PDF.")

    return JSONResponse({
        "status": "success",
        "message": f"Successfully uploaded and indexed '{file.filename}'",
        "active_document": file.filename
    })


@app.post("/api/query")
async def query_document(request: QueryRequest):
    """Answer from retrieved PDF context and return the retrieved source references."""
    global global_rag_engine
    
    if not global_rag_engine:
        return JSONResponse({
            "status": "error",
            "answer": "No PDF document has been uploaded yet. Please upload a PDF file first.",
            "sources": [],
            "citation_note": "No source passages are available until a PDF is indexed."
        })

    response = global_rag_engine.query(
        question=request.question,
        top_k=request.top_k,
        min_score=request.min_score,
        summarize=False
    )

    return JSONResponse({
        "status": "success",
        "answer_status": response["status"],
        "question": request.question,
        "answer": response["answer"],
        "sources": response["sources"],
        "active_document": active_document_name,
        "claims": response.get("claims", []),
        "citation_note": response["citation_note"]
    })


@app.get("/api/status")
async def get_status():
    """Get active pipeline status and loaded document names."""
    return JSONResponse({
        "is_ready": global_rag_engine is not None,
        "active_document": active_document_name
    })


# Mount static directory for frontend HTML/CSS/JS
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
