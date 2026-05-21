from __future__ import annotations

import re
from typing import Dict


VALID_COMPANIES = {"hackerrank", "claude", "visa"}


def _normalize(value: str | None) -> str:
    return (value or "").strip().lower()


def _text(issue: str | None, subject: str | None = None) -> str:
    return f"{subject or ''}\n{issue or ''}".strip().lower()


class Classifier:
    def __init__(self) -> None:
        self.company_patterns: Dict[str, tuple[str, ...]] = {
            "hackerrank": (
                r"\bhackerrank\b",
                r"\bassessment\b",
                r"\btest\b",
                r"\bcandidate\b",
                r"\bproctor\b",
                r"\bskillup\b",
                r"\bscreen\b",
                r"\binvitation\b",
                r"\binvite\b",
                r"\binterview\b",
                r"\bquestion leak\b",
            ),
            "claude": (
                r"\bclaude\b",
                r"\banthropic\b",
                r"\bbedrock\b",
                r"\bclaude code\b",
                r"\bclaude desktop\b",
                r"\bapi key\b",
                r"\bconsole\b",
                r"\bmax plan\b",
                r"\bmcp\b",
                r"\bchrome\b",
                r"\bdesktop\b",
                r"\bprompt\b",
            ),
            "visa": (
                r"\bvisa\b",
                r"\bcard\b",
                r"\bmerchant\b",
                r"\bcheckout\b",
                r"\bchargeback\b",
                r"\bdispute\b",
                r"\bfraud\b",
                r"\btravel\s+cheques?\b",
                r"\bsmall business\b",
                r"\bpayment\b",
                r"\binvoice\b",
            ),
        }
        self.feature_patterns = (
            r"\bfeature request\b",
            r"\brequest (?:a|an|the)?\s*feature\b",
            r"\bplease add\b",
            r"\bcan you add\b",
            r"\bwould like to\b",
            r"\benhancement\b",
            r"\bsupport for\b",
            r"\badd support\b",
        )
        self.bug_patterns = (
            r"\bbug\b",
            r"\bnot working\b",
            r"\bdoes not work\b",
            r"\bdoesn't work\b",
            r"\bbroken\b",
            r"\berror\b",
            r"\bfail(?:ed|ing)?\b",
            r"\bcrash(?:ed|ing)?\b",
            r"\bissue\b",
            r"\bunable to\b",
            r"\bwon't\b",
            r"\bcan't\b",
            r"\bnot able\b",
        )
        self.invalid_patterns = (
            r"^\s*$",
            r"\btest only\b",
            r"\blorem ipsum\b",
            r"\bspam\b",
            r"\bfoobar\b",
        )
        self.high_risk_patterns = (
            r"\bbilling\b",
            r"\brefund\b",
            r"\bpayment\b",
            r"\binvoice\b",
            r"\bfraud\b",
            r"\bhack(?:ed|ing)?\b",
            r"\bsecurity\b",
            r"\bbreach\b",
            r"\bdelete(?:\s+my)?\s+account\b",
            r"\bclose(?:\s+my)?\s+account\b",
            r"\baccount deletion\b",
            r"\bgdpr\b",
            r"\bprivacy\b",
            r"\blaw(?:suit)?\b",
            r"\blegal\b",
            r"\bcontract\b",
        )

    def classify_company(self, issue: str | None, subject: str | None, company: str | None) -> str:
        provided = _normalize(company)
        if provided in VALID_COMPANIES:
            return provided

        text = _text(issue, subject)
        scores = {name: 0 for name in VALID_COMPANIES}
        for name, patterns in self.company_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text, flags=re.IGNORECASE):
                    scores[name] += 1

        best_company, best_score = max(scores.items(), key=lambda item: item[1])
        sorted_scores = sorted(scores.values(), reverse=True)
        second_best = sorted_scores[1] if len(sorted_scores) > 1 else 0
        if best_score == 0 or best_score == second_best:
            return "unknown"
        return best_company

    def classify_request_type(self, issue: str | None) -> str:
        text = _normalize(issue)
        if not text or any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in self.invalid_patterns):
            return "invalid"
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in self.feature_patterns):
            return "feature_request"
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in self.bug_patterns):
            return "bug"
        return "product_issue"

    def is_high_risk(self, issue: str | None) -> bool:
        text = _normalize(issue)
        return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in self.high_risk_patterns)

    def risk_reason(self, issue: str | None) -> str | None:
        text = _normalize(issue)
        if not text:
            return None
        risk_groups = {
            "billing-payments": (r"\bbilling\b", r"\brefund\b", r"\bpayment\b", r"\binvoice\b"),
            "fraud-security": (r"\bfraud\b", r"\bhack(?:ed|ing)?\b", r"\bsecurity\b", r"\bbreach\b"),
            "privacy-legal": (r"\bdelete(?:\s+my)?\s+account\b", r"\bgdpr\b", r"\bprivacy\b", r"\blegal\b", r"\blaw(?:suit)?\b", r"\bcontract\b"),
        }
        for label, patterns in risk_groups.items():
            if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
                return label
        return None
