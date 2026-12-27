import json
import unittest

from src.citation_validation import CitationValidationError, validate_cited_claims


class CitationValidationTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            {
                "index": 1,
                "source_file": "guide.pdf",
                "page": 3,
                "similarity_score": 0.82,
                "preview": "Purchases require written approval.",
                "content": "All purchases require written approval before ordering.",
            }
        ]

    def test_returns_canonical_citation_for_exact_source_quote(self):
        payload = {
            "abstain": False,
            "claims": [{
                "text": "Approval is required before ordering.",
                "evidence": [{
                    "source_index": 1,
                    "quote": "All purchases require written approval before ordering.",
                }],
            }],
        }

        result = validate_cited_claims(json.dumps(payload), self.sources)

        self.assertIn("[Doc 1, Page 3]", result["answer"])
        self.assertEqual(result["sources"][0]["evidence_quotes"], [
            "All purchases require written approval before ordering."
        ])
        self.assertNotIn("content", result["sources"][0])

    def test_rejects_source_id_not_in_retrieved_results(self):
        payload = {
            "abstain": False,
            "claims": [{
                "text": "Approval is required.",
                "evidence": [{"source_index": 2, "quote": "Approval is required."}],
            }],
        }

        with self.assertRaises(CitationValidationError):
            validate_cited_claims(json.dumps(payload), self.sources)

    def test_rejects_quote_not_found_in_retrieved_text(self):
        payload = {
            "abstain": False,
            "claims": [{
                "text": "No approval is needed.",
                "evidence": [{"source_index": 1, "quote": "No approval is needed."}],
            }],
        }

        with self.assertRaises(CitationValidationError):
            validate_cited_claims(json.dumps(payload), self.sources)

    def test_abstention_has_no_citations(self):
        result = validate_cited_claims(
            json.dumps({"abstain": True, "claims": []}),
            self.sources,
        )

        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
