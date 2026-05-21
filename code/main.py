from __future__ import annotations

import csv
import logging
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from classifier import Classifier
from corpus_loader import CorpusLoader, SupportDoc
from response_generator import ResponseGenerator
from retriever import HybridRetriever
from router import Router


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
LOGGER = logging.getLogger("support_triage")


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", text)


def _slug_to_phrase(value: str) -> str:
    value = value.replace("-", " ").replace("_", " ").strip()
    return re.sub(r"\s+", " ", value).title() if value else value


class SupportTriageAgent:
    def __init__(self, repo_root: str | Path | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
        self.loader = CorpusLoader(self.repo_root / "data")
        self.classifier = Classifier()
        self.retriever = HybridRetriever(self.loader.get_all_docs())
        self.router = Router(self.classifier)
        self.generator = ResponseGenerator()

    def _infer_product_area(self, issue: str, company: str, retriever_results: List[dict]) -> str:
        if retriever_results:
            doc = retriever_results[0]["doc"]
            if getattr(doc, "product_area", ""):
                return doc.product_area

        text = issue.lower()
        company = (company or "").lower()
        risk_reason = self.classifier.risk_reason(issue)
        if risk_reason:
            return risk_reason

        mapping = {
            "hackerrank": [
                (r"\btest\b|\bassessment\b|\binvite\b|\binvitation\b", "assessment"),
                (r"\bproctor\b|\bintegrity\b|\bplagiarism\b|\bcheat\b", "test-integrity"),
                (r"\bteam\b|\brole\b|\bpermissions?\b|\badmin\b", "teams-management"),
                (r"\breport\b|\binsight\b|\banalytics\b", "reports"),
                (r"\bbilling\b|\bsubscription\b|\blicense\b", "billing"),
                (r"\bsso\b|\bscim\b|\bintegration\b", "integrations"),
                (r"\bskillup\b|\bcertif", "skillup"),
            ],
            "claude": [
                (r"\bbilling\b|\binvoice\b|\bpayment\b", "billing-and-pricing"),
                (r"\bdelete\b|\baccount\b|\bsession\b|\bprivacy\b", "account-management"),
                (r"\bdesktop\b|\bchrome\b|\bmobile\b", "apps-and-clients"),
                (r"\bapi\b|\bconsole\b|\bkey\b|\bprompt\b", "api-and-console"),
                (r"\bcode\b", "claude-code"),
                (r"\bbedrock\b", "amazon-bedrock"),
            ],
            "visa": [
                (r"\bfraud\b|\bsecurity\b", "fraud-protection"),
                (r"\bdispute\b|\bchargeback\b|\bmerchant\b", "dispute-resolution"),
                (r"\btravel\b|\bexchange rate\b|\bcheque\b", "travel-support"),
                (r"\bcheckout\b|\bfees\b|\brules\b", "consumer"),
            ],
        }
        for pattern, area in mapping.get(company, []):
            if re.search(pattern, text, flags=re.IGNORECASE):
                return area
        if company:
            return _slug_to_phrase(company)
        return "General Support"

    def process_ticket(self, issue: str, subject: str, company: str) -> Dict[str, str]:
        issue_text = _normalize_text(issue)
        subject_text = _normalize_text(subject)
        company_text = _normalize_text(company)
        combined_text = " ".join(part for part in [subject_text, issue_text] if part).strip()

        inferred_company = self.classifier.classify_company(issue_text, subject_text, company_text)
        request_type = self.classifier.classify_request_type(issue_text or subject_text)
        retrieval_company = inferred_company if inferred_company != "unknown" else None
        retriever_results = self.retriever.retrieve(combined_text or issue_text or subject_text, top_k=5, company=retrieval_company)
        product_area = self._infer_product_area(combined_text or issue_text, inferred_company, retriever_results)
        should_reply = self.router.should_reply(combined_text or issue_text, inferred_company, retriever_results)

        if should_reply:
            response = self.generator.generate(combined_text or issue_text, inferred_company, retriever_results)
            top_doc = retriever_results[0]["doc"] if retriever_results else None
            justification = (
                f"Strong corpus match from {top_doc.company.title()} / {top_doc.product_area} with no high-risk indicators."
                if top_doc
                else "Strong corpus match with no high-risk indicators."
            )
            status = "replied"
        else:
            reason = self.router.get_escalation_reason(combined_text or issue_text, inferred_company, retriever_results)
            response = f"I am escalating this ticket to a human support agent because {reason}."
            justification = reason.capitalize() + "."
            status = "escalated"

        return {
            "status": status,
            "product_area": product_area,
            "response": response,
            "justification": justification,
            "request_type": request_type,
        }


def _normalize_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    column_map = {column.lower().strip(): column for column in df.columns}
    required = ["issue", "subject", "company"]
    missing = [column for column in required if column not in column_map]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {', '.join(missing)}")
    return df.rename(columns={column_map[key]: key for key in required})


def process_csv(input_path: str | Path, output_path: str | Path) -> None:
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    LOGGER.info("Loading tickets from %s", input_path)
    df = pd.read_csv(input_path)
    df = _normalize_input_columns(df)

    agent = SupportTriageAgent()
    records: List[Dict[str, str]] = []
    for idx, row in df.iterrows():
        issue = _normalize_text(row.get("issue"))
        subject = _normalize_text(row.get("subject"))
        company = _normalize_text(row.get("company"))
        try:
            record = agent.process_ticket(issue, subject, company)
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.exception("Failed to process row %d: %s", idx, exc)
            record = {
                "status": "escalated",
                "product_area": "General Support",
                "response": "I am escalating this ticket to a human support agent because the ticket could not be processed safely.",
                "justification": f"Processing error: {exc}",
                "request_type": "invalid",
            }
        records.append(record)

    output_df = pd.DataFrame(records, columns=["status", "product_area", "response", "justification", "request_type"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False, quoting=csv.QUOTE_MINIMAL)
    LOGGER.info("Wrote %d triage results to %s", len(output_df), output_path)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    input_path = repo_root / "support_tickets" / "support_tickets.csv"
    output_path = repo_root / "support_tickets" / "output.csv"
    process_csv(input_path, output_path)


if __name__ == "__main__":
    main()
