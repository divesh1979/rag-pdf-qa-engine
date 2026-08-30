import os
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


class VectorStoreManager:
    """
    Manages vector database creation, embedding generation, FAISS indexing,
    local storage persistence, and similarity retrieval.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize vector store manager with embedding model.
        
        Args:
            model_name: HuggingFace model string for dense vector embedding generation.
        """
        print(f"Loading embedding model: {model_name}...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store: Optional[FAISS] = None

    def create_vector_store(self, chunks: List[Document]) -> FAISS:
        """
        Generate embeddings and build FAISS vector index from document chunks.
        
        Args:
            chunks: List of chunked Document objects.
            
        Returns:
            FAISS vector store instance.
        """
        if not chunks:
            raise ValueError("No text chunks provided for vector store generation.")

        print(f"Generating embeddings for {len(chunks)} text chunks...")
        self.vector_store = FAISS.from_documents(chunks, self.embedding_model)
        print("FAISS vector store successfully created.")
        return self.vector_store

    def save_local(self, save_path: str) -> None:
        """Persist FAISS index and metadata locally."""
        if not self.vector_store:
            raise ValueError("No active vector store to save.")
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        self.vector_store.save_local(save_path)
        print(f"Vector store saved to disk at: {save_path}")

    def load_local(self, load_path: str) -> FAISS:
        """Load persistent FAISS index from disk."""
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"No saved vector store found at: {load_path}")

        print(f"Loading saved vector store from: {load_path}...")
        self.vector_store = FAISS.load_local(
            load_path, 
            self.embedding_model,
            allow_dangerous_deserialization=True
        )
        return self.vector_store

    def retrieve(
        self, 
        query: str, 
        top_k: int = 4, 
        min_score: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Perform similarity search against vector store with relevance scoring.
        
        Args:
            query: User search query.
            top_k: Maximum number of relevant chunks to retrieve.
            min_score: Minimum similarity score threshold.
            
        Returns:
            List of structured dictionary results containing chunk content, metadata, and score.
        """
        if not self.vector_store:
            raise ValueError("Vector store is not initialized. Create or load an index first.")

        # FAISS similarity_search_with_score returns L2 distance or Cosine distance depending on normalization
        results_with_score: List[Tuple[Document, float]] = self.vector_store.similarity_search_with_score(
            query, k=top_k
        )

        formatted_results = []
        for doc, score in results_with_score:
            # Convert L2 distance score to normalized similarity score [0, 1] for display
            similarity_score = round(1.0 / (1.0 + float(score)), 4)
            
            if similarity_score >= min_score:
                formatted_results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": similarity_score,
                    "source_file": doc.metadata.get("source_file", doc.metadata.get("source", "Unknown Document")),
                    "page": doc.metadata.get("page", "N/A")
                })

        return formatted_results
