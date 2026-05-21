from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.parse import unquote


LOGGER = logging.getLogger(__name__)


def _normalize_segment(value: str) -> str:
    cleaned = unquote(value).strip().lower()
    cleaned = cleaned.replace(" ", "-").replace("_", "-")
    cleaned = re.sub(r"-+", "-", cleaned)
    return cleaned


def _slug_to_phrase(value: str) -> str:
    cleaned = unquote(value).replace("-", " ").replace("_", " ").strip()
    cleaned = " ".join(cleaned.split())
    return cleaned.title() if cleaned else value


def _extract_title(content: str, fallback_name: str) -> str:
    for line in content.splitlines():
        stripped = line.strip().lstrip("\ufeff")
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return _slug_to_phrase(fallback_name)


def _derive_product_area(company: str, rel_path: Path) -> str:
    parent_parts = list(rel_path.parts[:-1])
    parts: List[str] = []
    for part in parent_parts:
        decoded = _normalize_segment(part)
        lowered = decoded.lower()
        if lowered in {"", ".", "support", "docs"}:
            continue
        if lowered.startswith("index"):
            continue
        parts.append(decoded)

    normalized_company = _normalize_segment(company)
    if not parts:
        stem = _normalize_segment(rel_path.stem)
        if stem and stem != "index":
            if normalized_company == "visa":
                return stem
            if normalized_company == "claude" and stem not in {"index"}:
                return stem
            if normalized_company == "hackerrank" and stem not in {"index"}:
                return stem
        return normalized_company
    if normalized_company == "hackerrank":
        return parts[0] if parts else normalized_company
    if normalized_company == "claude":
        if parts and parts[0] == "claude" and len(parts) > 1:
            return parts[1]
        return parts[0] if parts else normalized_company
    if normalized_company == "visa":
        if parts and parts[0] == "support" and len(parts) > 1:
            return parts[1]
        return parts[0] if parts else normalized_company
    if len(parts) == 1:
        return parts[0]
    return parts[0]


@dataclass(frozen=True)
class SupportDoc:
    company: str
    path: Path
    relative_path: str
    title: str
    content: str
    product_area: str
    search_text: str


class CorpusLoader:
    def __init__(self, data_root: str | Path | None = None) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]
        self.data_root = Path(data_root) if data_root is not None else self.repo_root / "data"
        self.company_roots = {
            "hackerrank": self.data_root / "hackerrank",
            "claude": self.data_root / "claude",
            "visa": self.data_root / "visa",
        }
        self._docs: List[SupportDoc] = []
        self._docs_by_company: Dict[str, List[SupportDoc]] = {key: [] for key in self.company_roots}
        self._load()

    def _load(self) -> None:
        if not self.data_root.exists():
            raise FileNotFoundError(f"Corpus root not found: {self.data_root}")

        loaded = 0
        for company, root in self.company_roots.items():
            if not root.exists():
                LOGGER.warning("Corpus directory missing for %s: %s", company, root)
                continue
            for path in sorted(root.rglob("*.md")):
                try:
                    content = path.read_text(encoding="utf-8", errors="ignore").strip()
                except Exception as exc:  # pragma: no cover - defensive
                    LOGGER.exception("Failed to read corpus file %s: %s", path, exc)
                    continue
                if not content:
                    continue
                rel_path = path.relative_to(root)
                title = _extract_title(content, path.stem)
                product_area = _derive_product_area(company, rel_path)
                search_text = "\n".join(
                    [
                        f"Company: {company}",
                        f"Path: {rel_path.as_posix()}",
                        f"Title: {title}",
                        content,
                    ]
                )
                doc = SupportDoc(
                    company=company,
                    path=path,
                    relative_path=rel_path.as_posix(),
                    title=title,
                    content=content,
                    product_area=product_area,
                    search_text=search_text,
                )
                self._docs.append(doc)
                self._docs_by_company[company].append(doc)
                loaded += 1

        LOGGER.info(
            "Loaded %d markdown docs across %d companies from %s",
            loaded,
            len([company for company, docs in self._docs_by_company.items() if docs]),
            self.data_root,
        )
        for company, docs in self._docs_by_company.items():
            LOGGER.info("  %s: %d docs", company, len(docs))

    def get_all_docs(self) -> List[SupportDoc]:
        return list(self._docs)

    def get_company_docs(self, company: str) -> List[SupportDoc]:
        normalized = (company or "").strip().lower()
        if normalized not in self._docs_by_company:
            return []
        return list(self._docs_by_company[normalized])
