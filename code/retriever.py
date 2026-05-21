from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import]
from sklearn.metrics.pairwise import cosine_similarity  # type: ignore[import]

from corpus_loader import SupportDoc

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer  # type: ignore[import]
else:
    SentenceTransformer = None  # type: ignore[assignment]

LOGGER = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    doc: SupportDoc
    score: float
    tfidf_score: float
    dense_score: float


class HybridRetriever:
    def __init__(
        self,
        docs: List[SupportDoc],
        dense_weight: float = 0.55,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.docs = list(docs)
        self.dense_weight = dense_weight
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform([doc.search_text for doc in self.docs]) if self.docs else None
        self.model = None
        self.dense_matrix: Optional[np.ndarray] = None
        self._load_dense_model(model_name)

    def _load_dense_model(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]

            self.model = SentenceTransformer(model_name)
            self.dense_matrix = self.model.encode(
                [doc.search_text for doc in self.docs],
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            LOGGER.info("Loaded dense retriever model %s", model_name)
        except Exception as exc:  # pragma: no cover - depends on runtime cache
            self.model = None
            self.dense_matrix = None
            LOGGER.warning("Dense retrieval unavailable, falling back to TF-IDF only: %s", exc)

    def _candidate_indices(self, company: str | None) -> List[int]:
        normalized = (company or "").strip().lower()
        if not normalized or normalized == "unknown":
            return list(range(len(self.docs)))
        return [idx for idx, doc in enumerate(self.docs) if doc.company == normalized]

    @staticmethod
    def _keyword_bonus(query: str, doc: SupportDoc) -> float:
        query_tokens = {token for token in query.lower().split() if len(token) > 2}
        title_tokens = set(doc.title.lower().split())
        path_tokens = set(doc.relative_path.lower().replace("/", " ").replace("-", " ").split())
        overlap = len(query_tokens & (title_tokens | path_tokens))
        return min(0.08, 0.02 * overlap)

    def retrieve(self, query: str, top_k: int = 5, company: str | None = None) -> List[dict]:
        if not query or not self.docs:
            return []

        candidate_indices = self._candidate_indices(company)
        if not candidate_indices:
            candidate_indices = list(range(len(self.docs)))

        candidate_docs = [self.docs[idx] for idx in candidate_indices]
        query_tfidf = self.vectorizer.transform([query])
        candidate_tfidf = self.tfidf_matrix[candidate_indices] if self.tfidf_matrix is not None else None
        if candidate_tfidf is None:
            tfidf_scores = np.zeros(len(candidate_docs), dtype=float)
        else:
            tfidf_scores = cosine_similarity(query_tfidf, candidate_tfidf).ravel()

        if self.model is not None and self.dense_matrix is not None:
            query_dense = self.model.encode(
                [query],
                batch_size=1,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0]
            candidate_dense = self.dense_matrix[candidate_indices]
            dense_scores = candidate_dense @ query_dense
        else:
            dense_scores = np.zeros(len(candidate_docs), dtype=float)

        tfidf_norm = np.clip(tfidf_scores, 0.0, 1.0)
        dense_norm = np.clip((dense_scores + 1.0) / 2.0, 0.0, 1.0) if dense_scores.size else np.zeros(len(candidate_docs))
        combined = self.dense_weight * dense_norm + (1.0 - self.dense_weight) * tfidf_norm

        ranked: List[RetrievalResult] = []
        for idx, doc in enumerate(candidate_docs):
            score = float(combined[idx] + self._keyword_bonus(query, doc))
            ranked.append(
                RetrievalResult(
                    doc=doc,
                    score=score,
                    tfidf_score=float(tfidf_norm[idx]),
                    dense_score=float(dense_norm[idx]),
                )
            )
        ranked.sort(key=lambda result: result.score, reverse=True)

        results: List[dict] = []
        for result in ranked[:top_k]:
            results.append(
                {
                    "doc": result.doc,
                    "score": result.score,
                    "tfidf_score": result.tfidf_score,
                    "dense_score": result.dense_score,
                }
            )
        return results

