# Enterprise Document Q&A Engine (RAG System)

A production-ready **Retrieval-Augmented Generation (RAG)** platform built with Python, LangChain, FAISS Vector Indexing, SentenceTransformers, and Groq Llama 3.1 LLM, featuring page-level source citations and an interactive Streamlit Web UI.

---

## 🌟 Architecture & Key Features

* **Multi-Format PDF Ingestion & Dynamic Chunking:** Uses `PyPDFLoader` and `RecursiveCharacterTextSplitter` with configurable chunk sizes and metadata normalization.
* **Hybrid Retrieval and Reranking:** Combines FAISS semantic retrieval with BM25 keyword retrieval using reciprocal-rank fusion, then reranks candidates with a cross-encoder. This improves the chance of finding both paraphrases and exact technical terms; the CPU reranker adds query latency and its score is not a confidence probability.
* **LLM Prompt Guardrails:** Groq `llama-3.1-8b-instant` is instructed to answer from retrieved context. Prompts can reduce unsupported answers but cannot guarantee that the model will never hallucinate.
* **Evidence-Checked Citations:** Each answer claim must include a retrieved source ID and exact quote; the app checks that the quote occurs in the extracted chunk and generates citation labels from trusted metadata. This does not prove that the quote logically supports the claim.
* **Page-Level Source Citations:** Shows document name, page number, embedding cosine similarity, and evidence quotes. Similarity is not a probability that an answer is correct.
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
| **Retrieval** | FAISS + BM25 + cross-encoder | Dense and lexical candidates are fused by rank, then reranked. The `0.25` cosine cutoff filters dense candidates only; BM25 matches remain eligible. |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker scores order candidates; they are not probabilities. CPU inference adds latency, and the model is downloaded/cached on first use. |
| **Chunk Size / Overlap** | `800 / 150 chars` | Preserves full paragraph context without exceeding LLM context windows. |
| **LLM Inference** | Groq (`llama-3.1-8b-instant`) | Ultra-fast token generation (~500+ tokens/sec) for real-time chat UX. |
