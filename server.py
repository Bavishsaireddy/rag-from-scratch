"""
server.py — FastAPI REST API for the RAG Pipeline

Wraps the core RAG engine (RAG.PY) as an HTTP API with three endpoints:
  - GET  /status  → Check if a document is loaded
  - POST /upload  → Upload a PDF, extract text, chunk, and embed
  - POST /ask     → Ask a question and get an AI-generated answer with sources

Designed to be consumed by the Lovable.dev React frontend.
CORS is enabled for all origins to allow cross-origin requests from any frontend host.

Usage:
    uvicorn server:app --reload --port 8000
"""

import os
import shutil
from pathlib import Path

import fitz  # PyMuPDF for PDF text extraction
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import RAG  # Core RAG engine (chunking, embedding, retrieval, generation)

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PDF RAG Q&A API",
    description="Upload a PDF and ask questions — powered by Claude and Sentence Transformers.",
    version="1.0.0",
)

# Allow requests from any origin (Lovable.dev, localhost, tunnels, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory for storing uploaded PDFs
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# In-Memory Document State
# ---------------------------------------------------------------------------
# Stores the currently loaded document's chunks and embeddings.
# In production, this would be replaced by a vector database (e.g. Pinecone, ChromaDB).

doc_state = {
    "loaded": False,
    "filename": None,
    "num_pages": 0,
    "num_chunks": 0,
    "chunks": None,
    "embeddings": None,
}


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    """Payload for the /ask endpoint."""
    query: str
    top_k: int = 3


class ChunkResult(BaseModel):
    """A single retrieved chunk with its relevance score."""
    score: float
    index: int
    text: str


class AskResponse(BaseModel):
    """Response from the /ask endpoint — answer + supporting chunks."""
    answer: str
    chunks: list[ChunkResult]


class StatusResponse(BaseModel):
    """Response from the /status endpoint — current document state."""
    loaded: bool
    filename: str | None
    num_pages: int
    num_chunks: int


class UploadResponse(BaseModel):
    """Response from the /upload endpoint — processing summary."""
    filename: str
    num_pages: int
    num_chunks: int
    message: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/status", response_model=StatusResponse)
def get_status():
    """Check whether a document is currently loaded and return its stats."""
    return StatusResponse(
        loaded=doc_state["loaded"],
        filename=doc_state["filename"],
        num_pages=doc_state["num_pages"],
        num_chunks=doc_state["num_chunks"],
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file for processing.

    Pipeline: save to disk → extract text → chunk → embed → cache in memory.
    Replaces any previously loaded document.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save the uploaded file to the uploads directory
    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        # Extract text from every page of the PDF
        doc = fitz.open(str(save_path))
        num_pages = len(doc)
        full_text = ""
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            full_text += f"\n--- Page {page_num + 1} --- \n {text}"
        doc.close()

        # Chunk the extracted text and compute embeddings
        chunks = RAG.chunk_document(full_text)
        embeddings = RAG.embed_chunks(chunks)

        # Cache results in memory for subsequent /ask requests
        doc_state["loaded"] = True
        doc_state["filename"] = file.filename
        doc_state["num_pages"] = num_pages
        doc_state["num_chunks"] = len(chunks)
        doc_state["chunks"] = chunks
        doc_state["embeddings"] = embeddings

        return UploadResponse(
            filename=file.filename,
            num_pages=num_pages,
            num_chunks=len(chunks),
            message=f"Successfully processed {num_pages} pages into {len(chunks)} chunks.",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {e}")


@app.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    """
    Ask a question about the currently loaded document.

    Retrieves the top-k most relevant chunks via cosine similarity,
    then generates a grounded answer using Claude.
    """
    if not doc_state["loaded"]:
        raise HTTPException(
            status_code=400,
            detail="No document loaded. Upload a PDF first.",
        )

    # Retrieve the most relevant chunks for the query
    top_chunks = RAG.retrieve(
        req.query,
        doc_state["chunks"],
        doc_state["embeddings"],
        top_k=req.top_k,
    )

    # Format chunk results for the response
    chunk_results = [
        ChunkResult(score=float(score), index=idx, text=text)
        for score, idx, text in top_chunks
    ]

    # Generate a grounded answer using the retrieved context
    answer = RAG.generate_answer(req.query, top_chunks)

    return AskResponse(answer=answer, chunks=chunk_results)
