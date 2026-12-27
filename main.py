"""
CLI Test Harness for Enterprise RAG Document Q&A System.
Demonstrates PDF ingestion, FAISS vector indexing, and query execution with page citations.
"""

import os
import sys
from dotenv import load_dotenv

from src.document_loader import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_engine import AdvancedRAGEngine

load_dotenv()


def run_cli():
    print("=" * 60)
    print(" Enterprise RAG Document Q&A Engine - CLI Test Harness")
    print("=" * 60)

    pdf_dir = os.path.join(os.path.dirname(__file__), "data", "pdf")
    if not os.path.exists(pdf_dir):
        print(f"Error: PDF directory not found at {pdf_dir}")
        sys.exit(1)

    print(f"\n1. Ingesting PDF documents from: {pdf_dir}")
    processor = DocumentProcessor(chunk_size=800, chunk_overlap=150)
    documents = processor.load_directory(pdf_dir)

    if not documents:
        print("No PDF files found in data/pdf/. Please add PDFs to run tests.")
        sys.exit(1)

    print(f"   Loaded {len(documents)} raw document page(s).")
    chunks = processor.split_documents(documents)
    print(f"   Generated {len(chunks)} text chunks.")

    print("\n2. Building hybrid FAISS and BM25 indexes...")
    vector_mgr = VectorStoreManager(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_mgr.create_vector_store(chunks)

    print("\n3. Initializing RAG Engine (cross-encoder reranker and Groq Llama-3.1-8B)...")
    rag = AdvancedRAGEngine(vector_manager=vector_mgr)

    print("\n4. Running Sample Test Query...")
    test_query = "What are the main topics discussed in these documents?"
    print(f"   Query: '{test_query}'")
    print("-" * 50)

    result = rag.query(test_query, top_k=3, summarize=True)

    print(f"\n[Answer]:\n{result['answer']}\n")
    print(f"[Status]: {result['status']}")
    print(f"[Citation Note]: {result['citation_note']}\n")

    print("[Source Citations]:")
    for src in result['sources']:
        dense_score = src["similarity_score"] if src["similarity_score"] is not None else "BM25 only"
        print(
            f"  • Doc [{src['index']}]: {src['source_file']} (Page {src['page']}) | "
            f"Reranker: {src['rerank_score']} | Dense cosine: {dense_score}"
        )
        for quote in src.get("evidence_quotes", []) or [src["preview"]]:
            print(f"    Evidence: {quote}\n")

    if result.get('summary'):
        print(f"[Executive Summary]:\n{result['summary']}\n")

    print("=" * 60)
    print(" RAG System Test Complete. Run 'streamlit run app.py' for Web UI!")
    print("=" * 60)


if __name__ == "__main__":
    run_cli()
