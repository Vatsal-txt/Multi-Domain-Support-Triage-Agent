from __future__ import annotations

import logging
from typing import List

from classifier import Classifier


LOGGER = logging.getLogger(__name__)


class Router:
    def __init__(self, classifier: Classifier, min_score: float = 0.14, min_margin: float = 0.02) -> None:
        self.classifier = classifier
        self.min_score = min_score
        self.min_margin = min_margin

    def should_reply(self, issue: str, company: str, retriever_results: List[dict]) -> bool:
        if self.classifier.is_high_risk(issue):
            return False
        if not retriever_results:
            return False

        top = retriever_results[0]
        top_score = float(top.get("score", 0.0))
        if top_score < self.min_score:
            return False

        if len(retriever_results) > 1:
            second_score = float(retriever_results[1].get("score", 0.0))
            if top_score - second_score < self.min_margin and top_score < (self.min_score + 0.10):
                return False

        if company and company != "unknown":
            doc_company = getattr(top["doc"], "company", "")
            if doc_company and doc_company != company and top_score < (self.min_score + 0.08):
                return False

        return True

    def get_escalation_reason(self, issue: str, company: str, retriever_results: List[dict]) -> str:
        if self.classifier.is_high_risk(issue):
            reason = self.classifier.risk_reason(issue)
            if reason:
                friendly = reason.replace("-", " ")
                return f"it involves {friendly}, which requires human review"
            return "it involves a sensitive topic that requires human review"

        if not retriever_results:
            return "I could not find a strong match in the provided corpus"

        top = retriever_results[0]
        top_score = float(top.get("score", 0.0))
        if top_score < self.min_score:
            return "the best corpus matches are too weak to answer safely"

        if len(retriever_results) > 1:
            second_score = float(retriever_results[1].get("score", 0.0))
            if top_score - second_score < self.min_margin:
                return "the matching articles are too ambiguous to answer confidently"

        return "the case needs human review to avoid an unsupported answer"
