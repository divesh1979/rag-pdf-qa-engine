import os
import re
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

DEFAULT_MIN_COSINE_SIMILARITY = 0.25
_RRF_K = 60


class VectorStoreManager:
    """
    Manages hybrid BM25 and FAISS retrieval with cross-encoder reranking.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        """
        Initialize dense embeddings and a cross-encoder reranker.
        
        Args:
            model_name: HuggingFace model string for dense vector embedding generation.
            reranker_model_name: HuggingFace cross-encoder model used to rerank candidates.
        """
        print(f"Loading embedding model: {model_name}...")
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print(f"Loading reranker model: {reranker_model_name}...")
        self.reranker = CrossEncoder(reranker_model_name, device="cpu")
        self.vector_store: Optional[FAISS] = None
        self.bm25_index: Optional[BM25Okapi] = None
        self.chunks_by_id: Dict[int, Document] = {}
        self.tokens_by_id: Dict[int, List[str]] = {}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def _set_chunks(self, chunks: List[Document]) -> None:
        ordered_chunks = sorted(chunks, key=lambda doc: doc.metadata["rag_chunk_id"])
        self.chunks_by_id = {
            doc.metadata["rag_chunk_id"]: doc
            for doc in ordered_chunks
        }
        tokenized_chunks = [self._tokenize(doc.page_content) for doc in ordered_chunks]
        self.tokens_by_id = {
            doc.metadata["rag_chunk_id"]: tokens
            for doc, tokens in zip(ordered_chunks, tokenized_chunks)
        }
        self.bm25_index = BM25Okapi(tokenized_chunks) if any(tokenized_chunks) else None

    def create_vector_store(self, chunks: List[Document]) -> FAISS:
        """
        Generate embeddings, build FAISS and BM25 indexes, and assign stable chunk IDs.
        
        Args:
            chunks: List of chunked Document objects.
            
        Returns:
            FAISS vector store instance.
        """
        if not chunks:
            raise ValueError("No text chunks provided for vector store generation.")

        indexed_chunks = [
            Document(
                page_content=chunk.page_content,
                metadata={**chunk.metadata, "rag_chunk_id": chunk_id},
            )
            for chunk_id, chunk in enumerate(chunks)
        ]
        print(f"Generating embeddings and BM25 index for {len(indexed_chunks)} text chunks...")
        self.vector_store = FAISS.from_documents(indexed_chunks, self.embedding_model)
        self._set_chunks(indexed_chunks)
        print("Hybrid indexes successfully created.")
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
        chunks = []
        for docstore_id in self.vector_store.index_to_docstore_id.values():
            doc = self.vector_store.docstore.search(docstore_id)
            if not isinstance(doc, Document) or "rag_chunk_id" not in doc.metadata:
                raise ValueError("Saved index is missing hybrid retrieval chunk metadata.")
            chunks.append(doc)
        self._set_chunks(chunks)
        return self.vector_store

    def retrieve(
        self, 
        query: str, 
        top_k: int = 4, 
        min_score: float = DEFAULT_MIN_COSINE_SIMILARITY
    ) -> List[Dict[str, Any]]:
        """
        Retrieve a hybrid candidate set and rerank it with a cross-encoder.
        
        Args:
            query: User search query.
            top_k: Maximum number of relevant chunks to retrieve.
            min_score: Minimum cosine similarity for dense candidates in [-1, 1].
            
        Returns:
            Reranked chunks with dense cosine, reciprocal-rank-fusion, and reranker scores.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1.0 and 1.0.")

        if not self.vector_store or not self.chunks_by_id:
            raise ValueError("Indexes are not initialized. Create or load an index first.")

        candidate_k = min(len(self.chunks_by_id), max(20, top_k * 4))
        results_with_score: List[Tuple[Document, float]] = self.vector_store.similarity_search_with_score(
            query, k=candidate_k
        )

        fused_scores: Dict[int, float] = {}
        dense_scores: Dict[int, float] = {}
        for rank, (doc, score) in enumerate(results_with_score, start=1):
            chunk_id = doc.metadata["rag_chunk_id"]
            similarity_score = round(max(-1.0, min(1.0, 1.0 - float(score) / 2.0)), 4)
            dense_scores[chunk_id] = similarity_score
            if similarity_score >= min_score:
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank)

        query_tokens = self._tokenize(query)
        if self.bm25_index is not None and query_tokens:
            lexical_scores = self.bm25_index.get_scores(query_tokens)
            query_token_set = set(query_tokens)
            matching_ids = [
                chunk_id
                for chunk_id, tokens in self.tokens_by_id.items()
                if query_token_set.intersection(tokens)
            ]
            lexical_ranks = sorted(
                matching_ids,
                key=lambda chunk_id: (-float(lexical_scores[chunk_id]), chunk_id),
            )
            for rank, chunk_id in enumerate(lexical_ranks[:candidate_k], start=1):
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank)

        if not fused_scores:
            return []

        candidate_ids = sorted(
            fused_scores,
            key=lambda chunk_id: (-fused_scores[chunk_id], chunk_id),
        )
        rerank_pairs = [
            (query, self.chunks_by_id[chunk_id].page_content)
            for chunk_id in candidate_ids
        ]
        rerank_scores = self.reranker.predict(rerank_pairs)
        reranked = sorted(
            zip(candidate_ids, rerank_scores),
            key=lambda item: (-float(item[1]), item[0]),
        )

        results = []
        for chunk_id, rerank_score in reranked[:top_k]:
            doc = self.chunks_by_id[chunk_id]
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": dense_scores.get(chunk_id),
                "hybrid_score": round(fused_scores[chunk_id], 6),
                "rerank_score": round(float(rerank_score), 4),
                "source_file": doc.metadata.get("source_file", doc.metadata.get("source", "Unknown Document")),
                "page": doc.metadata.get("page", "N/A")
            })

        return results
