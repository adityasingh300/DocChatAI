"""Hybrid BM25 + TF-IDF + Reciprocal Rank Fusion (RRF) document retriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .document_processor import DocumentChunk

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "what", "when", "where", "which", "who", "why", "how", "can",
    "could", "should", "would", "do", "does", "did", "this", "these", "those",
    "they", "their", "them", "you", "your", "we", "our", "i", "me", "my",
}


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its fused relevance score and sub-scores."""

    chunk: DocumentChunk
    score: float
    tfidf_score: float
    bm25_score: float


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return tokens


class HybridRetriever:
    """In-memory hybrid retriever combining TF-IDF cosine similarity and BM25 via RRF."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks: list[DocumentChunk] = list(chunks)
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return

        texts = [c.text for c in self.chunks]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english" if len(texts) > 1 else None,
        )
        try:
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)
        except ValueError:
            # Fallback when vocabulary is empty after stop-word filtering
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 1), lowercase=True)
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)

        self._doc_tokens = [tokenize(t, remove_stopwords=True) for t in texts]
        for tokens in self._doc_tokens:
            for unique_tok in set(tokens):
                self._doc_freqs[unique_tok] += 1

        lengths = [len(tokens) for tokens in self._doc_tokens]
        self._avg_doc_len = sum(lengths) / max(1, len(lengths))

    def _compute_bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=float)
        if not query_tokens or n_docs == 0:
            return scores

        avg_len = max(self._avg_doc_len, 1.0)
        for idx, doc_tokens in enumerate(self._doc_tokens):
            if not doc_tokens:
                continue
            tf_counts = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            score = 0.0
            for q_tok in query_tokens:
                tf = tf_counts.get(q_tok, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores[idx] = score
        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k relevant chunks ranked by Reciprocal Rank Fusion."""
        if not self.chunks or not query.strip():
            return []

        candidate_indices = [
            i
            for i, chunk in enumerate(self.chunks)
            if not source_filter or source_filter == "All Documents" or chunk.source == source_filter
        ]
        if not candidate_indices:
            return []

        # 1. TF-IDF cosine similarity
        assert self._vectorizer is not None and self._tfidf_matrix is not None
        query_vec = self._vectorizer.transform([query])
        tfidf_raw = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        # 2. BM25 lexical similarity
        query_tokens = tokenize(query, remove_stopwords=True) or tokenize(query, remove_stopwords=False)
        bm25_raw = self._compute_bm25_scores(query_tokens)

        # Normalize BM25 to [0, 1] for interpretable display
        max_bm25 = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / max_bm25 if max_bm25 > 0 else bm25_raw

        # Rank within candidate pool for Reciprocal Rank Fusion (k=60)
        tfidf_ranked = sorted(candidate_indices, key=lambda i: tfidf_raw[i], reverse=True)
        bm25_ranked = sorted(candidate_indices, key=lambda i: bm25_raw[i], reverse=True)

        tfidf_rank_map = {idx: rank for rank, idx in enumerate(tfidf_ranked, start=1)}
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}

        rrf_k = 60.0
        scored_items: list[tuple[int, float]] = []
        for idx in candidate_indices:
            # Give a small boost when actual lexical/cosine match > 0 so zero-match chunks fall behind
            signal_bonus = 0.5 * float(tfidf_raw[idx]) + 0.5 * float(bm25_norm[idx])
            rrf_score = (1.0 / (rrf_k + tfidf_rank_map[idx])) + (1.0 / (rrf_k + bm25_rank_map[idx]))
            combined = rrf_score + signal_bonus
            scored_items.append((idx, combined))

        scored_items.sort(key=lambda item: item[1], reverse=True)
        limit = min(max(1, top_k), len(scored_items))

        results: list[RetrievedChunk] = []
        for idx, combined_score in scored_items[:limit]:
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=round(float(combined_score), 4),
                    tfidf_score=round(float(tfidf_raw[idx]), 4),
                    bm25_score=round(float(bm25_norm[idx]), 4),
                )
            )
        return results

    def extract_top_keywords(self, limit: int = 12) -> list[tuple[str, int]]:
        """Return the most frequent informative terms across indexed chunks."""
        counts: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            counts.update(tokens)
        return counts.most_common(limit)
