# PDF RAG Q&A — AI-Powered Document Intelligence

A **basic, from-scratch implementation** of a Retrieval-Augmented Generation (RAG) pipeline — built to demonstrate every core stage of RAG with clean, readable code and no black-box abstractions.

This project intentionally avoids high-level RAG frameworks (like LangChain or LlamaIndex) so that every step — PDF extraction, chunking, embedding, vector similarity search, and LLM answer generation — is written explicitly in Python. It's a great starting point for anyone learning how RAG works under the hood.

> **What makes this a "basic" RAG?**
> - No vector database — embeddings are stored in a simple NumPy array in memory
> - No framework magic — every pipeline stage is a plain Python function you can read and modify
> - No complex retrieval strategies — straightforward cosine similarity over all chunks
> - No reranking or query expansion — just the fundamental retrieve-then-generate pattern
>
> This is the foundation. From here you can add a vector DB, reranking, hybrid search, multi-document support, and more.

Powered by **Claude (Anthropic)** for answer generation and **Sentence Transformers** for semantic search.

> **Live Frontend:** Built with [Lovable.dev](https://lovable.dev) — an AI-generated React UI connected to this backend via API.

---

## How It Works

```
┌─────────────┐     ┌──────────────────────────────────────────────────┐
│  Lovable UI  │────▶│              FastAPI Backend                     │
│  (React)     │◀────│                                                  │
└─────────────┘     │  1. Upload PDF ──▶ Extract text (PyMuPDF)        │
                    │  2. Chunk text ──▶ Split into overlapping pieces  │
                    │  3. Embed chunks ──▶ Sentence Transformer vectors │
                    │  4. Ask question ──▶ Cosine similarity retrieval  │
                    │  5. Generate answer ──▶ Claude (Anthropic API)    │
                    └──────────────────────────────────────────────────┘
```

### RAG Pipeline

1. **PDF Ingestion** — PyMuPDF extracts text from every page of the uploaded PDF.
2. **Chunking** — The text is split into overlapping word-level chunks (100 words each, 20-word overlap) to preserve context across boundaries.
3. **Embedding** — Each chunk is converted into a 384-dimensional vector using the `all-MiniLM-L6-v2` sentence transformer model.
4. **Retrieval** — When a question is asked, it's embedded the same way and compared against all chunks using cosine similarity. The top-k most relevant chunks are selected.
5. **Generation** — The retrieved chunks are passed as context to Claude, which generates a grounded, accurate answer.

---

## Tech Stack

| Layer       | Technology                        | Purpose                          |
|-------------|-----------------------------------|----------------------------------|
| Frontend    | **Lovable.dev** (React + Tailwind)| Drag-and-drop PDF upload + chat  |
| Backend API | **FastAPI** + **Uvicorn**         | REST API serving the RAG pipeline|
| PDF Parsing | **PyMuPDF (fitz)**                | Text extraction from PDFs        |
| Embeddings  | **Sentence Transformers**         | Semantic vector embeddings       |
| LLM         | **Claude** (Anthropic API)        | Answer generation from context   |
| Math        | **NumPy**                         | Cosine similarity computation    |

---

## Lovable.dev Frontend

The frontend is built and hosted on [Lovable.dev](https://lovable.dev) — an AI-powered app builder that generates a full React + TypeScript + Tailwind UI.

### What the UI provides:
- **Drag-and-drop PDF upload** with processing status indicators
- **Chat interface** for asking natural language questions about your document
- **Source display** showing retrieved chunks with relevance scores for transparency
- **Dark-themed, responsive design** that works on desktop and mobile

### Connecting Lovable to the backend:
1. Start the FastAPI server locally (see below)
2. Expose it via a tunnel (e.g. Cloudflare Tunnel) to get a public URL
3. Set the `API_BASE` in the Lovable project to the tunnel URL
4. Upload a PDF through the UI and start asking questions

---

## Setup

### Prerequisites
- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/BASIC_RAG.git
cd BASIC_RAG

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your-api-key-here
```

---

## Usage

### Option 1: API Server (for Lovable UI)

```bash
source venv/bin/activate
uvicorn server:app --reload --port 8000
```

#### API Endpoints

| Method | Endpoint   | Description                        | Body / Params                  |
|--------|------------|------------------------------------|--------------------------------|
| GET    | `/status`  | Check if a document is loaded      | —                              |
| POST   | `/upload`  | Upload and process a PDF           | `multipart/form-data` (file)   |
| POST   | `/ask`     | Ask a question about the document  | `{ "query": "...", "top_k": 3 }` |

Interactive API docs available at: **http://localhost:8000/docs**

#### Exposing locally for Lovable (Cloudflare Tunnel)

```bash
brew install cloudflared
cloudflared tunnel --url http://localhost:8000
```

This gives you a public `https://...trycloudflare.com` URL to use in Lovable.

### Option 2: CLI Mode

```bash
source venv/bin/activate
python RAG.PY path/to/your.pdf
```

This loads the PDF, runs preset questions, then enters interactive mode where you can type questions directly in the terminal.

---

## Project Structure

```
BASIC_RAG/
├── RAG.PY              # Core RAG engine (PDF loading, chunking, embedding, retrieval, generation)
├── server.py           # FastAPI server wrapping the RAG engine as a REST API
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed to git)
├── .gitignore          # Files excluded from version control
├── uploads/            # Temporary storage for uploaded PDFs (auto-created)
└── venv/               # Python virtual environment (not committed to git)
```

---

## License

MIT
