# Parallel Minds: Personal Knowledge Assistant API

Parallel Minds is a production-quality, Retrieval-Augmented Generation (RAG) Personal Knowledge Assistant API. It enables users to upload PDF documents and interact with them using natural language. The system retrieves relevant information using semantic similarity search and generates accurate, citation-backed answers with OpenAI GPT models, minimizing hallucinations and grounding responses in the uploaded knowledge base.

---

## 1. Problem Statement

Professionals, students, and developers manage vast amounts of knowledge distributed across research papers, documentation, notes, and PDFs. Manually searching through these files is slow and inefficient. While generic AI assistants are conversational, they:
- Do not have access to private documents.
- Hallucinate details when unsure.
- Lack verifiable references and citations for their claims.

---

## 2. Solution Architecture

Parallel Minds transforms static documents into a queryable semantic index:

```
[ PDF Upload ]
      │
      ▼
[ Text Extraction (PyPDF) ]
      │
      ▼
[ Intelligent Chunking (Recursive Splitter) ]
      │
      ▼
[ OpenAI Embeddings (text-embedding-3-small) ]
      │
      ▼
[ Vector Storage (ChromaDB Persistent Client) ]
```

```
[ User Question ]
      │
      ▼
[ Query Rewriter (GPT-4o-mini optimization) ]
      │
      ▼
[ Semantic Retrieval (Top 5 Chunks from Chroma) ]
      │
      ▼
[ Context Assembly & Grounding Prompt ]
      │
      ▼
[ Answer Generation (GPT-4o-mini) ]
      │
      ▼
[ Response with Page-Level Source Citations ]
```

---

## 4. Setup Instructions

### Prerequisites
- Python 3.12+
- Docker & Docker Compose (optional, for containerization)
- OpenAI API Key

### Option A: Local Installation

1. **Clone & Navigate:**
   ```bash
   cd parallel-minds
   ```

2. **Setup Virtual Environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Configuration:**
   Copy `.env.example` to `.env` and fill in your OpenAI API Key:
   ```bash
   cp .env.example .env
   ```

5. **Run the Server:**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
   Access the Swagger UI at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

### Option B: Docker Compose Startup

Build and launch the containerized application (including the persistent database volume) with one command:

```bash
docker-compose up --build
```
The application will be running at [http://localhost:8000](http://localhost:8000) and API documentation at [http://localhost:8000/docs](http://localhost:8000/docs).

---
