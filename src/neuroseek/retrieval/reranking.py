from __future__ import annotations
from typing import Protocol

class Reranker(Protocol):
    def score(self, query: str, documents: list[str]) -> list[float]: ...

class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try: from sentence_transformers import CrossEncoder
        except ImportError as exc: raise ImportError("Install neuroseek[embeddings]") from exc
        self.model = CrossEncoder(model)
    def score(self, query: str, documents: list[str]) -> list[float]:
        raw = self.model.predict([(query, document) for document in documents])
        return [1.0 / (1.0 + __import__("math").exp(-float(value))) for value in raw]

