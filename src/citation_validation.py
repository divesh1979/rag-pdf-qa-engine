import json
import re
from typing import Any, Dict, List


class CitationValidationError(ValueError):
    """Raised when generated claims cannot be tied to retrieved source text."""


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def validate_cited_claims(
    raw_response: Any,
    retrieved_sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Validate structured claims and exact evidence quotes against retrieved chunks."""
    if not isinstance(raw_response, str):
        raise CitationValidationError("The model response was not plain text.")

    try:
        payload = json.loads(raw_response)
    except json.JSONDecodeError as error:
        raise CitationValidationError("The model response was not valid JSON.") from error

    if not isinstance(payload, dict):
        raise CitationValidationError("The model response must be a JSON object.")

    abstain = payload.get("abstain")
    claims = payload.get("claims")
    if type(abstain) is not bool or not isinstance(claims, list):
        raise CitationValidationError("The response is missing the required abstain and claims fields.")

    if abstain:
        if claims:
            raise CitationValidationError("An abstaining response must not include claims.")
        return {
            "answer": "Insufficient information available in the provided documents.",
            "claims": [],
            "sources": [],
            "status": "abstained",
        }

    if not claims:
        raise CitationValidationError("A non-abstaining response must contain at least one cited claim.")

    sources_by_index = {
        source["index"]: source
        for source in retrieved_sources
        if type(source.get("index")) is int
    }
    cited_sources: Dict[int, Dict[str, Any]] = {}
    validated_claims = []
    answer_lines = []

    for claim in claims:
        if not isinstance(claim, dict):
            raise CitationValidationError("Each claim must be a JSON object.")

        text = claim.get("text")
        evidence = claim.get("evidence")
        if not isinstance(text, str) or not text.strip():
            raise CitationValidationError("Each claim must have non-empty text.")
        if re.search(r"\[\s*Doc\s+\d+", text, re.IGNORECASE):
            raise CitationValidationError("Claims must not provide their own citation labels.")
        if not isinstance(evidence, list) or not evidence:
            raise CitationValidationError("Every claim must include at least one evidence quote.")

        validated_evidence = []
        cited_labels = []
        for item in evidence:
            if not isinstance(item, dict):
                raise CitationValidationError("Each evidence item must be a JSON object.")

            source_index = item.get("source_index")
            quote = item.get("quote")
            if type(source_index) is not int or source_index not in sources_by_index:
                raise CitationValidationError("A claim referenced a source that was not retrieved.")
            if not isinstance(quote, str) or not quote.strip():
                raise CitationValidationError("Every evidence item must include a non-empty quote.")

            source = sources_by_index[source_index]
            if _normalize_whitespace(quote) not in _normalize_whitespace(source.get("content", "")):
                raise CitationValidationError("An evidence quote did not exactly match its retrieved source text.")

            cited_source = cited_sources.setdefault(
                source_index,
                {
                    key: value
                    for key, value in source.items()
                    if key != "content"
                } | {"evidence_quotes": []},
            )
            if quote not in cited_source["evidence_quotes"]:
                cited_source["evidence_quotes"].append(quote)

            cited_labels.append(f"[Doc {source_index}, Page {source['page']}]")
            validated_evidence.append({
                "source_index": source_index,
                "source_file": source["source_file"],
                "page": source["page"],
                "quote": quote,
            })

        labels = list(dict.fromkeys(cited_labels))
        validated_claims.append({
            "text": text.strip(),
            "evidence": validated_evidence,
        })
        answer_lines.append(f"{text.strip()} {' '.join(labels)}")

    ordered_sources = [
        cited_sources[index]
        for index in sorted(cited_sources)
    ]
    return {
        "answer": "\n\n".join(answer_lines),
        "claims": validated_claims,
        "sources": ordered_sources,
        "status": "citation_checked",
    }
