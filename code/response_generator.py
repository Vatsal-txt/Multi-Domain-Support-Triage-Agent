from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Iterable, List

from corpus_loader import SupportDoc


LOGGER = logging.getLogger(__name__)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _split_paragraphs(text: str) -> List[str]:
    chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n", text or "") if chunk.strip()]
    return chunks


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _word_count(text: str) -> int:
    return len(_tokenize(text))


class ResponseGenerator:
    def __init__(self, max_words: int = 300) -> None:
        self.max_words = max_words

    def _score_chunk(self, query_tokens: set[str], chunk: str) -> float:
        if not chunk:
            return 0.0
        tokens = _tokenize(chunk)
        if not tokens:
            return 0.0
        overlap = sum(1 for token in tokens if token in query_tokens)
        phrase_bonus = 0.0
        lowered = chunk.lower()
        for phrase in ("how to", "steps", "you can", "to do this", "support", "contact"):
            if phrase in lowered:
                phrase_bonus += 0.25
        return overlap / max(20, len(tokens)) + phrase_bonus

    def _extract_answer(self, query: str, doc: SupportDoc) -> str:
        query_tokens = set(_tokenize(query))
        paragraphs = _split_paragraphs(doc.content)
        if not paragraphs:
            return doc.content.strip()

        scored = sorted(
            ((self._score_chunk(query_tokens, paragraph), paragraph) for paragraph in paragraphs),
            key=lambda item: item[0],
            reverse=True,
        )
        best_paragraphs = [paragraph for score, paragraph in scored if score > 0][:2]
        if not best_paragraphs:
            best_paragraphs = paragraphs[:2]

        candidate_text = "\n\n".join(best_paragraphs)
        sentences = _split_sentences(candidate_text)
        if len(sentences) > 4:
            candidate_text = " ".join(sentences[:4])

        # Preserve short step lists or direct policy language when present.
        if _word_count(candidate_text) > self.max_words:
            sentences = _split_sentences(candidate_text)
            truncated: List[str] = []
            total_words = 0
            for sentence in sentences:
                sentence_words = _word_count(sentence)
                if truncated and total_words + sentence_words > self.max_words:
                    break
                truncated.append(sentence)
                total_words += sentence_words
            candidate_text = " ".join(truncated)

        return candidate_text.strip()

    @staticmethod
    def _trim(text: str, max_words: int) -> str:
        tokens = text.split()
        if len(tokens) <= max_words:
            return text.strip()
        return " ".join(tokens[:max_words]).rstrip(" ,;:") + "..."

    def generate(self, issue: str, company: str, retrieved_docs: List[dict]) -> str:
        if not retrieved_docs:
            return "I could not find a grounded answer in the provided support corpus."

        top_docs = retrieved_docs[:2]
        company_label = company.title() if company and company != "unknown" else "the support corpus"
        parts: List[str] = []
        for index, result in enumerate(top_docs):
            doc = result["doc"]
            answer = self._extract_answer(issue, doc)
            if not answer:
                continue
            if index == 0:
                parts.append(f"For {company_label}, the most relevant article is {doc.title}. {answer}")
            else:
                parts.append(f"Also, {doc.title} adds: {answer}")

        response = " ".join(parts).strip()
        response = re.sub(r"\s+", " ", response)
        response = self._trim(response, self.max_words)
        if not response:
            return "I could not find a grounded answer in the provided support corpus."
        return response

