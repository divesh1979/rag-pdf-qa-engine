# Enterprise Document Q&A Engine (RAG System)

A production-ready **Retrieval-Augmented Generation (RAG)** platform built with Python, LangChain, FAISS Vector Indexing, SentenceTransformers, and Groq Llama 3.1 LLM, featuring page-level source citations and an interactive Streamlit Web UI.

---

## 🌟 Architecture & Key Features

* **Multi-Format PDF Ingestion & Dynamic Chunking:** Uses `PyPDFLoader` and `RecursiveCharacterTextSplitter` with configurable chunk sizes and metadata normalization.
* **Dense Vector Search with FAISS:** Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings for fast, accurate semantic retrieval with similarity scoring and score thresholding.
* **LLM Guardrails & Hallucination Prevention:** Groq `llama-3.1-8b-instant` model enforced with strict system prompts—guaranteeing factual responses strictly derived from retrieved documents.
* **Page-Level Source Citations:** Automatically attaches document name, page number, similarity confidence score, and text previews for every answer.
* **Interactive Streamlit Web Dashboard (`app.py`):** Real-time PDF file uploader, configurable retrieval sliders (Top-K, Chunk Size, Overlap), and multi-turn chat history interface.
* **Modular Software Design:** Fully decoupled components inside `src/` (`document_loader.py`, `vector_store.py`, `rag_engine.py`).

---

## 📂 Project Directory Structure

```text
my-ml-project/
├── data/
│   └── pdf/                # Input PDF documents directory (includes sample resume)
├── src/
│   ├── __init__.py         # Package initialization
│   ├── document_loader.py  # PDF loading & dynamic chunking
│   ├── vector_store.py     # FAISS vector store indexing & similarity retrieval
│   └── rag_engine.py       # RAG execution pipeline, LLM guardrails & citations
├── app.py                  # Streamlit Web Application Dashboard
├── main.py                 # CLI Test Harness
├── requirements.txt        # Package dependencies
└── README.md               # Documentation
```

---

## 🚀 Quick Start Instructions

### 1. Setup Environment & Install Dependencies
```bash
cd /path/to/my-ml-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Groq API Key
Add your Groq API key to `.env`:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 3. Run Web Interface (Streamlit)
```bash
streamlit run app.py
```

### 4. Run CLI Test Harness
```bash
python main.py
```

---

## 📊 Technical Performance & Optimization Trade-offs

| Parameter | Selected Value | Rationale / Trade-off |
|---|---|---|
| **Embedding Model** | `all-MiniLM-L6-v2` | 384-dim dense vectors; high semantic quality with low CPU latency. |
| **Vector Store** | `FAISS` | Extremely low-overhead memory search with L2/Cosine similarity scoring. |
| **Chunk Size / Overlap** | `800 / 150 chars` | Preserves full paragraph context without exceeding LLM context windows. |
| **LLM Inference** | Groq (`llama-3.1-8b-instant`) | Ultra-fast token generation (~500+ tokens/sec) for real-time chat UX. |
