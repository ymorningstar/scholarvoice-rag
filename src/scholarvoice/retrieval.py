"""Deterministic BM25 retrieval over lecture units."""

from __future__ import annotations

import math
import re

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text) if len(match.group(0)) >= 2]


def matched_terms(query: str, text: str, limit: int = 12) -> list[str]:
    """Query terms that literally occur in the unit, in query order, deduplicated."""
    present = set(tokenize(text))
    seen: list[str] = []
    for term in tokenize(query):
        if term in present and term not in seen:
            seen.append(term)
            if len(seen) == limit:
                break
    return seen


class BM25:
    def __init__(self, documents: list[str], k1: float = K1, b: float = B) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(document) for document in documents]
        self.doc_freq: dict[str, int] = {}
        for tokens in self.documents:
            for term in set(tokens):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
        self.lengths = [len(tokens) for tokens in self.documents]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.documents else 0.0

    def scores(self, query: str) -> list[float]:
        if not self.documents:
            return []
        terms = tokenize(query)
        if not terms:
            return [0.0] * len(self.documents)
        total_docs = len(self.documents)
        idf = {
            term: math.log(1 + (total_docs - self.doc_freq[term] + 0.5) / (self.doc_freq[term] + 0.5))
            for term in set(terms)
            if term in self.doc_freq
        }
        results: list[float] = []
        for tokens, length in zip(self.documents, self.lengths):
            frequencies: dict[str, int] = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * (length / self.avg_length if self.avg_length else 0))
            for term in terms:
                if term not in idf:
                    continue
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                score += idf[term] * (frequency * (self.k1 + 1)) / (frequency + norm)
            results.append(round(score, 6))
        return results
