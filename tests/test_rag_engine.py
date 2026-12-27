import json
import unittest
from types import SimpleNamespace

from src.rag_engine import AdvancedRAGEngine


class FakeVectorManager:
    def retrieve(self, question, top_k, min_score):
        return [{
            "content": "All purchases require written approval before ordering.",
            "source_file": "guide.pdf",
            "page": 3,
            "similarity_score": 0.82,
            "hybrid_score": 0.03,
            "rerank_score": 4.2,
        }]


class FakeLLM:
    def __init__(self, content):
        self.content = content

    def invoke(self, messages):
        return SimpleNamespace(content=self.content)


class RAGEngineCitationTests(unittest.TestCase):
    def make_engine(self, payload):
        engine = object.__new__(AdvancedRAGEngine)
        engine.vector_manager = FakeVectorManager()
        engine.llm = FakeLLM(json.dumps(payload))
        engine.history = []
        return engine

    def test_returns_canonical_citation_and_verbatim_evidence(self):
        engine = self.make_engine({
            "abstain": False,
            "claims": [{
                "text": "Approval is required before ordering.",
                "evidence": [{
                    "source_index": 1,
                    "quote": "All purchases require written approval before ordering.",
                }],
            }],
        })

        result = engine.query("Is approval required?", summarize=False)

        self.assertEqual(result["status"], "citation_checked")
        self.assertIn("[Doc 1, Page 3]", result["answer"])
        self.assertEqual(
            result["sources"][0]["evidence_quotes"],
            ["All purchases require written approval before ordering."],
        )

    def test_hides_generated_claims_when_evidence_quote_is_invalid(self):
        engine = self.make_engine({
            "abstain": False,
            "claims": [{
                "text": "Approval is not required.",
                "evidence": [{
                    "source_index": 1,
                    "quote": "Approval is not required.",
                }],
            }],
        })

        result = engine.query("Is approval required?", summarize=False)

        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["sources"], [])
        self.assertNotIn("Approval is not required.", result["answer"])


if __name__ == "__main__":
    unittest.main()
