import unittest
from unittest.mock import Mock

from langchain_core.documents import Document

from src.vector_store import VectorStoreManager


class FakeBM25:
    def get_scores(self, query_tokens):
        return [-1.0, -0.5, -0.25]


class FakeReranker:
    scores_by_text = {
        "semantic candidate": 0.1,
        "exact keyword candidate": 0.9,
        "second keyword candidate": 0.8,
    }

    def predict(self, pairs):
        return [self.scores_by_text[text] for _, text in pairs]


class VectorStoreHybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        chunks = [
            Document(
                page_content="semantic candidate",
                metadata={"rag_chunk_id": 0, "source_file": "guide.pdf", "page": 1},
            ),
            Document(
                page_content="exact keyword candidate",
                metadata={"rag_chunk_id": 1, "source_file": "guide.pdf", "page": 2},
            ),
            Document(
                page_content="second keyword candidate",
                metadata={"rag_chunk_id": 2, "source_file": "guide.pdf", "page": 3},
            ),
        ]
        self.manager = object.__new__(VectorStoreManager)
        self.manager.vector_store = Mock()
        self.manager.vector_store.similarity_search_with_score.return_value = [
            (chunks[0], 0.2),
            (chunks[1], 1.6),
        ]
        self.manager.bm25_index = FakeBM25()
        self.manager.reranker = FakeReranker()
        self.manager.chunks_by_id = {chunk.metadata["rag_chunk_id"]: chunk for chunk in chunks}
        self.manager.tokens_by_id = {
            0: ["semantic", "candidate"],
            1: ["exact", "keyword", "candidate"],
            2: ["second", "keyword", "candidate"],
        }

    def test_keyword_candidates_survive_dense_cutoff_and_are_reranked(self):
        results = self.manager.retrieve(
            "keyword",
            top_k=2,
            min_score=0.25,
        )

        self.assertEqual(
            [result["content"] for result in results],
            ["exact keyword candidate", "second keyword candidate"],
        )
        self.assertEqual(results[0]["similarity_score"], 0.2)
        self.assertIsNone(results[1]["similarity_score"])
        self.assertEqual(results[0]["rerank_score"], 0.9)
        self.assertGreater(results[0]["hybrid_score"], 0)

    def test_rejects_invalid_minimum_score_and_top_k(self):
        with self.assertRaises(ValueError):
            self.manager.retrieve("query", top_k=2, min_score=1.1)
        with self.assertRaises(ValueError):
            self.manager.retrieve("query", top_k=0, min_score=0.25)


if __name__ == "__main__":
    unittest.main()
