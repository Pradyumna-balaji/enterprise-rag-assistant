# Enterprise RAG Data Assistant

Retrieval-Augmented Generation (RAG) assistant that ingests enterprise documents, creates embeddings, stores them in a vector database, retrieves relevant context, and generates grounded answers using an LLM.

## Architecture

```
Documents (PDF / TXT / MD)
        ↓
Ingestion + Chunking
        ↓
Embeddings (Sentence-Transformers / OpenAI)
        ↓
Vector Store (Chroma / FAISS)
        ↓
Retriever + LLM (via LangChain or direct)
        ↓
FastAPI Service
```

## Tech Stack
- **Python**, **LangChain** / **LlamaIndex** style
- **Sentence-Transformers** (local embeddings) or OpenAI
- **ChromaDB** / **FAISS**
- **FastAPI**
- **Docker**
- Optional: **AWS S3** for document storage

## Project Structure
```
enterprise_rag_assistant/
├── app/
│   ├── main.py              # FastAPI
│   ├── ingest.py            # Document ingestion
│   ├── retriever.py         # Retrieval logic
│   └── llm.py               # LLM wrapper
├── data/
│   └── sample_docs/         # Put your PDFs/TXTs here
├── vectorstore/             # Persisted Chroma DB
├── requirements.txt
├── Dockerfile
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Put documents in data/sample_docs/
# 2. Ingest
python -m app.ingest

# 3. Start API
uvicorn app.main:app --reload --port 8000
```

## API

| Method | Endpoint     | Description                    |
|--------|--------------|--------------------------------|
| POST   | `/ingest`    | Ingest new documents           |
| POST   | `/query`     | Ask a question                 |
| GET    | `/health`    | Health check                   |

### Example Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the leave policy?", "top_k": 4}'
```

## Features
- Chunking with overlap
- Metadata filtering
- Source citation in answers
- Local embeddings (no API key required for demo)
- Easy switch to OpenAI / Anthropic

---
**Author**: Pradyumna Balaji Akkaldevi  
**Target Roles**: ML Engineer / AI Engineer / Data Engineer
