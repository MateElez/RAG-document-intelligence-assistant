# RAG Document Intelligence Q&A Assistant

A production-style **Retrieval-Augmented Generation (RAG)** knowledge assistant that lets teams upload PDF documents and ask natural-language questions grounded in their own content—with answers backed by retrievable source citations.

---

## Overview

Organizations sit on large volumes of unstructured knowledge—contracts, policies, manuals, reports, and research PDFs. Searching these documents manually is slow, error-prone, and does not scale. Generic chatbots, meanwhile, hallucinate or lack access to proprietary files.

This system solves that gap by combining **document ingestion**, **semantic search**, and **grounded LLM generation**:

1. Users upload PDFs through a web UI or API.
2. Text is extracted, chunked, and embedded into a vector index.
3. Questions are answered using only the most relevant retrieved passages.
4. Responses include **source citations** so answers remain auditable and trustworthy.

The architecture separates concerns into a **FastAPI backend** (ingestion, retrieval, generation) and a **Streamlit frontend** (upload + conversational Q&A), making it easy to extend toward multi-tenant SaaS, internal knowledge bases, or client-facing document portals.

---

## Features

| Capability | Description |
|------------|-------------|
| **PDF document upload** | Validates, stores, and parses PDF files via `pypdf` with filename sanitization and corruption checks |
| **Document ingestion pipeline** | Saves uploads, extracts text, chunks, embeds, and indexes into FAISS on each upload |
| **Text chunking** | Fixed-size overlapping chunks (default 1,000 chars, 150 overlap) optimized for retrieval |
| **OpenAI embeddings** | `text-embedding-3-small` for document chunks and query vectors |
| **FAISS vector search** | In-memory `IndexFlatIP` with L2-normalized inner-product similarity |
| **Retrieval-Augmented Generation (RAG)** | Top-*k* chunk retrieval + `gpt-4o-mini` answers constrained to retrieved context |
| **Source citations** | Returns the exact text passages used to generate each answer |
| **FastAPI backend** | REST API with structured error handling, logging, and Pydantic models |
| **Streamlit frontend** | Chat-style UI with PDF upload, Q&A, and expandable source panels |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Client["Client Layer"]
        UI["Streamlit UI<br/>ui/streamlit_app.py"]
    end

    subgraph API["API Layer"]
        FAST["FastAPI<br/>app/main.py"]
        HEALTH["GET /health"]
        UPLOAD["POST /upload"]
        QUERY["POST /query"]
    end

    subgraph Ingestion["Ingestion Pipeline"]
        PDF["PDF Upload"]
        SAVE["Save to data/uploads/"]
        EXTRACT["Text Extraction<br/>pypdf"]
        CHUNK["Chunking<br/>chunking.py"]
        EMBED_DOC["Document Embeddings<br/>text-embedding-3-small"]
    end

    subgraph Retrieval["Retrieval Layer"]
        FAISS["FAISS Vector Store<br/>IndexFlatIP"]
        SEARCH["Top-K Similarity Search"]
    end

    subgraph Generation["Generation Layer"]
        EMBED_Q["Query Embedding"]
        LLM["GPT-4o-mini<br/>Context-Grounded Answer"]
        CITE["Source Citations"]
    end

    UI -->|HTTP| FAST
    FAST --> HEALTH
    FAST --> UPLOAD
    FAST --> QUERY

    UPLOAD --> PDF --> SAVE --> EXTRACT --> CHUNK --> EMBED_DOC --> FAISS

    QUERY --> EMBED_Q --> SEARCH
    FAISS --> SEARCH
    SEARCH --> LLM --> CITE
    CITE --> UI
    LLM --> UI
```

**Request flow (query):**

1. Embed the user question with OpenAI.
2. Search the FAISS index for the top 5 semantically similar chunks.
3. Pass retrieved context to the chat model with a strict system prompt: answer only from context, or reply with a fixed insufficient-context message.
4. Return the answer plus source chunk texts for transparency.

---

## Project Structure

```
RAG-Document Intelligence Q&A Assistant/
├── app/
│   ├── main.py                 # FastAPI app, routes, shared VectorStore instance
│   └── services/
│       ├── ingestion.py        # PDF validation, storage, text extraction
│       ├── chunking.py         # Overlapping text chunk splitter
│       ├── embeddings.py     # OpenAI batch embeddings for chunks
│       ├── vector_store.py     # FAISS in-memory index + similarity search
│       └── rag_pipeline.py     # End-to-end RAG: retrieve → generate → cite
├── ui/
│   └── streamlit_app.py        # Upload UI, chat interface, source expanders
├── data/
│   └── uploads/                # Persisted PDF files (gitignored contents)
├── .env.example                # Environment variable template
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container image for the API service
└── README.md
```

| Path | Role |
|------|------|
| `app/main.py` | Application entry point; wires upload/query endpoints to services |
| `app/services/ingestion.py` | PDF I/O, encryption guard, whitespace normalization |
| `app/services/chunking.py` | Configurable chunk size and overlap for RAG segments |
| `app/services/embeddings.py` | OpenAI embedding client with API error mapping |
| `app/services/vector_store.py` | FAISS index lifecycle and cosine-style IP search |
| `app/services/rag_pipeline.py` | Query embedding, retrieval, LLM completion, citation packaging |
| `ui/streamlit_app.py` | Thin HTTP client over the FastAPI backend |

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| **Language** | Python 3.10+ |
| **API framework** | FastAPI, Uvicorn |
| **Frontend** | Streamlit |
| **LLM / embeddings** | OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`) |
| **Vector search** | FAISS (`faiss-cpu`), NumPy |
| **PDF parsing** | pypdf |
| **HTTP client** | Requests |
| **Config** | python-dotenv |
| **Validation** | Pydantic v2 |
| **Containerization** | Docker (API-only image) |

---

## API Endpoints

Base URL (local): `http://localhost:8000`

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### `GET /health`

Liveness check for load balancers and deployment probes.

**Response `200`**

```json
{
  "status": "ok"
}
```

---

### `POST /upload`

Upload a PDF document for ingestion.

| | |
|---|---|
| **Content-Type** | `multipart/form-data` |
| **Field** | `file` (PDF) |

**Success `200`**

```json
{
  "filename": "policy-handbook.pdf",
  "text_length": 42891
}
```

**Errors**

| Status | Cause |
|--------|--------|
| `400` | Missing filename, non-PDF type, empty/corrupt/encrypted PDF |
| `500` | Unexpected server failure |

**Example**

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@./data/uploads/sample.pdf"
```

---

### `POST /query`

Ask a question against indexed document content.

**Request body**

```json
{
  "question": "What is the refund policy for annual subscriptions?"
}
```

| Field | Type | Constraints |
|-------|------|-------------|
| `question` | string | 1–10,000 characters |

**Success `200`**

```json
{
  "answer": "Annual subscriptions may be refunded within 30 days of purchase...",
  "sources": [
    "[Chunk text passage 1 used for retrieval]",
    "[Chunk text passage 2 used for retrieval]"
  ]
}
```

When the vector store is empty or context is insufficient, the API returns:

```json
{
  "answer": "I don't know based on provided documents",
  "sources": []
}
```

**Errors**

| Status | Cause |
|--------|--------|
| `400` | Empty question, missing API key, OpenAI errors |
| `500` | Unexpected pipeline failure |

**Example**

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the key terms in section 3."}'
```

---

## Local Setup

### Prerequisites

- Python **3.10+**
- An [OpenAI API key](https://platform.openai.com/api-keys)

### 1. Clone and configure

```bash
git clone <your-repo-url>
cd "RAG-Document Intelligence Q&A Assistant"

cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=sk-your-openai-api-key
RAG_API_BASE_URL=http://localhost:8000
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Start the API

From the project root:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Verify: [http://localhost:8000/health](http://localhost:8000/health)

### 4. Start the UI (separate terminal)

```bash
streamlit run ui/streamlit_app.py
```

Open the URL shown in the terminal (typically [http://localhost:8501](http://localhost:8501)).

### Docker (API only)

```bash
docker build -t rag-assistant-api .
docker run -p 8000:8000 --env-file .env rag-assistant-api
```

> The Streamlit UI runs outside the provided Dockerfile and connects via `RAG_API_BASE_URL`.

---

## Example Workflow

### Via Streamlit UI

1. **Upload** — Choose a PDF and click **Upload**. The backend stores the file, indexes it into FAISS, and reports extracted character count.
2. **Ask** — Type a question in the chat input (e.g., *"What are the eligibility requirements?"*).
3. **Review** — Read the grounded answer; expand **Sources** to inspect the retrieved passages.

### Via API (curl)

**Step 1 — Upload a document**

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@./your-document.pdf"
```

```json
{"filename": "your-document.pdf", "text_length": 15234}
```

**Step 2 — Ask a question**

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main deliverables listed in the contract?"}'
```

```json
{
  "answer": "The main deliverables include ...",
  "sources": ["...", "..."]
}
```

**Step 3 — Audit the answer**

Compare the `answer` field against each entry in `sources` to verify grounding and support compliance or legal review workflows.

---

## Business Value

| Use case | Value |
|----------|--------|
| **Internal knowledge bases** | Employees query HR, IT, and policy PDFs in seconds instead of opening dozens of files |
| **Legal & compliance** | Teams retrieve clause-level answers with citations for audit trails |
| **Customer support** | Agents surface product manual answers quickly with verifiable excerpts |
| **Sales enablement** | Reps pull spec-sheet facts from technical PDFs before client calls |
| **Research & due diligence** | Analysts interrogate long reports without manual skimming |

Because answers are **retrieval-grounded** rather than free-form, organizations reduce hallucination risk while still benefiting from natural-language interaction— a practical pattern for enterprise AI adoption.

---

## Future Improvements

Realistic upgrades for a production deployment:

- [ ] **Persistent vector storage** — Redis, Pinecone, Weaviate, or pgvector instead of in-memory FAISS
- [ ] **Multi-document & multi-tenant support** — Namespace indexes per user, team, or collection
- [ ] **Authentication & rate limiting** — API keys, OAuth2, and per-tenant quotas
- [ ] **Async ingestion** — Background workers (Celery, RQ, or cloud queues) for large PDFs
- [ ] **Hybrid retrieval** — Combine dense vectors with BM25 keyword search
- [ ] **Evaluation harness** — RAGAS or custom benchmarks for faithfulness and recall
- [ ] **Observability** — Structured logging, OpenTelemetry traces, and token/cost metrics
- [ ] **Additional formats** — DOCX, HTML, and web-page ingestion
- [ ] **CI/CD & tests** — Pytest coverage for ingestion, chunking, and retrieval edge cases

---

## License

Add your license here (e.g., MIT) before publishing to GitHub.

---

Built as a portfolio-grade AI engineering project demonstrating **document intelligence**, **vector search**, and **grounded LLM applications** end to end.
