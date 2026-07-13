from __future__ import annotations

import math
import re
from collections import Counter, defaultdict


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.casefold())


class BM25Index:
    """Small dependency-free BM25 index with batched rebuilds."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.documents: dict[str, Counter[str]] = {}
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, set[str]] = defaultdict(set)

    def add_many(self, records: list[tuple[str, str]]) -> None:
        for id_, text in records:
            self.remove([id_])
            terms = Counter(tokenize(text))
            self.documents[id_] = terms
            self.lengths[id_] = sum(terms.values())
            for term in terms:
                self.postings[term].add(id_)

    def remove(self, ids: list[str]) -> None:
        for id_ in ids:
            for term in self.documents.pop(id_, {}):
                self.postings[term].discard(id_)
            self.lengths.pop(id_, None)

    def search(self, query: str, top_k: int, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        count = len(self.documents)
        if not count:
            return []
        average = sum(self.lengths.values()) / count
        scores: dict[str, float] = defaultdict(float)
        for term in tokenize(query):
            matches = self.postings.get(term, set())
            if allowed_ids is not None:
                matches = matches & allowed_ids
            frequency = len(matches)
            if not frequency:
                continue
            inverse = math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for id_ in matches:
                tf = self.documents[id_][term]
                denominator = tf + self.k1 * (1 - self.b + self.b * self.lengths[id_] / average)
                scores[id_] += inverse * tf * (self.k1 + 1) / denominator
        return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:top_k]


def normalize_bm25(score: float, saturation: float = 8.0) -> float:
    return score / (score + saturation) if score > 0 else 0.0


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, record_id in enumerate(ranking, start=1):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (k + rank)
    return scores

