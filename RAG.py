"""
RAG.PY — Core Retrieval-Augmented Generation Engine

This module implements the full RAG pipeline:
  1. PDF text extraction using PyMuPDF
  2. Overlapping word-level chunking
  3. Semantic embedding via Sentence Transformers (all-MiniLM-L6-v2)
  4. Cosine similarity retrieval for finding relevant chunks
  5. Answer generation using Claude (Anthropic API)

Can be used standalone (CLI) or imported by server.py for the API.
"""

import os
import sys
import numpy as np
import fitz  # PyMuPDF — fast, lightweight PDF text extraction
import anthropic
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

load_dotenv()

# all-MiniLM-L6-v2: a compact 384-dim model optimized for semantic similarity.
# Good balance between speed and accuracy for RAG retrieval use cases.
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Anthropic client — requires ANTHROPIC_API_KEY in .env
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ---------------------------------------------------------------------------
# Stage 1: PDF Text Extraction
# ---------------------------------------------------------------------------

def load_pdf(pdf_path):
    """
    Extract raw text from every page of a PDF file.

    Each page's text is prefixed with a page marker (--- Page N ---) so the
    LLM can reference specific pages when answering questions.

    Args:
        pdf_path: Path to the PDF file (absolute or relative to this script).

    Returns:
        A single string containing all extracted text with page delimiters.
    """
    resolved_path = os.path.join(os.path.dirname(__file__), pdf_path)
    doc = fitz.open(resolved_path)
    num_pages = len(doc)

    full_text = ""
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        full_text += f"\n--- Page {page_num + 1} --- \n {text}"

    doc.close()
    print(f"[LOAD] Extracted {len(full_text)} characters from {num_pages} pages")
    return full_text


# ---------------------------------------------------------------------------
# Stage 2: Text Chunking
# ---------------------------------------------------------------------------

def chunk_document(text, chunk_size=100, overlap=20):
    """
    Split text into overlapping word-level chunks.

    Overlap ensures that information spanning chunk boundaries isn't lost
    during retrieval. Each chunk contains `chunk_size` words, and consecutive
    chunks share `overlap` words.

    Args:
        text:       The full document text to chunk.
        chunk_size: Number of words per chunk (default 100).
        overlap:    Number of overlapping words between consecutive chunks (default 20).

    Returns:
        A list of text chunks (strings).
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# Stage 3: Embedding
# ---------------------------------------------------------------------------

def embed_chunks(chunks):
    """
    Convert text chunks into dense vector embeddings using Sentence Transformers.

    The all-MiniLM-L6-v2 model produces 384-dimensional vectors that capture
    semantic meaning, enabling similarity-based retrieval.

    Args:
        chunks: List of text chunks to embed.

    Returns:
        A NumPy array of shape (num_chunks, 384) containing embeddings.
    """
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    return embeddings


# ---------------------------------------------------------------------------
# Stage 4: Retrieval
# ---------------------------------------------------------------------------

def cosine_similarity(vec1, vec2):
    """
    Compute cosine similarity between two vectors.

    Returns a value between -1 and 1, where 1 means identical direction
    (most semantically similar) and 0 means orthogonal (unrelated).
    """
    dot = np.dot(vec1, vec2)
    norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if norm == 0:
        return 0.0
    return dot / norm


def retrieve(query, chunks, chunk_embeddings, top_k=3):
    """
    Find the most relevant chunks for a given query using semantic search.

    The query is embedded with the same model, then compared against all chunk
    embeddings via cosine similarity. The top-k highest scoring chunks are returned.

    Args:
        query:            The user's natural language question.
        chunks:           List of text chunks.
        chunk_embeddings: Pre-computed embeddings array for all chunks.
        top_k:            Number of top results to return (default 3).

    Returns:
        A list of (score, index, chunk_text) tuples, sorted by relevance.
    """
    query_embedding = embedder.encode([query])[0]

    scores = []
    for i, chunk_emb in enumerate(chunk_embeddings):
        score = cosine_similarity(query_embedding, chunk_emb)
        scores.append((score, i, chunks[i]))

    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:top_k]


# ---------------------------------------------------------------------------
# Stage 5: Answer Generation
# ---------------------------------------------------------------------------

def generate_answer(query, retrieved_chunks):
    """
    Generate a natural language answer using Claude with retrieved context.

    The retrieved chunks are formatted and injected into the prompt so Claude
    can ground its answer in the actual document content, reducing hallucination.

    Args:
        query:            The user's question.
        retrieved_chunks: List of (score, index, text) tuples from retrieval.

    Returns:
        The generated answer as a string.
    """
    context = "\n\n".join([
        f"Chunk {i+1}:\n{chunk}"
        for i, (score, ix, chunk) in enumerate(retrieved_chunks)
    ])

    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the
provided context. If the context doesn't contain enough information, say so.

Context:
{context}

Question: {query}

Answer:"""

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# CLI Convenience Wrappers
# ---------------------------------------------------------------------------

# Module-level cache for CLI usage
_chunks = None
_embeddings = None


def load_document(filepath):
    """
    Full pipeline: load a PDF, chunk it, and embed all chunks.
    Results are cached in module globals for reuse by ask().
    """
    global _chunks, _embeddings

    print(f"\nLoading: {filepath}")
    text = load_pdf(filepath)

    print(f"\n[CHUNK] Splitting into chunks...")
    _chunks = chunk_document(text)
    print(f"[CHUNK] {len(_chunks)} chunks created")

    print(f"\n[EMBED] Embedding all chunks...")
    _embeddings = embed_chunks(_chunks)
    print(f"[EMBED] Done — shape: {_embeddings.shape}")


def ask(query):
    """
    Ask a question against the currently loaded document.
    Prints retrieval results and the generated answer.
    """
    if _chunks is None or _embeddings is None:
        print("No document loaded. Call load_document(filepath) first.")
        return

    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")

    top_chunks = retrieve(query, _chunks, _embeddings, top_k=3)

    print(f"\n[RETRIEVE] Top 3 chunks:")
    for score, idx, chunk in top_chunks:
        print(f"\n  Score : {score:.4f}")
        print(f"  Text  : {chunk[:120]}...")

    answer = generate_answer(query, top_chunks)
    print(f"\n[ANSWER]\n{answer}")

    return answer


# ---------------------------------------------------------------------------
# Main — CLI Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # Accept PDF path from command line, or fall back to default
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
    else:
        pdf_path = "contract.pdf"

    # Run the full pipeline
    load_document(pdf_path)

    # Preset demo questions
    ask("What are the reimbursement rates?")
    ask("What are the SLA timelines?")
    ask("How can the contract be terminated?")
    ask("What happens in case of fraud?")

    # Interactive loop — keep asking until the user quits
    print(f"\n{'='*60}")
    print("Interactive mode — type your questions (or 'quit' to exit)")
    print(f"{'='*60}")

    while True:
        user_input = input("\nYour question: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        if user_input:
            ask(user_input)
