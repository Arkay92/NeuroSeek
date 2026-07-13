from __future__ import annotations
from typing import Protocol
import numpy as np

class Embedder(Protocol):
    dimension: int
    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray: ...

def create_embedder(name: str, dimensions: int = 384) -> Embedder:
    if name == "hash":
        from .hash import HashEmbedder
        return HashEmbedder(dimensions)
    if name.startswith("openai:"):
        from .openai import OpenAIEmbedder
        return OpenAIEmbedder(name.split(":", 1)[1], dimensions)
    from .sentence_transformers import SentenceTransformerEmbedder
    return SentenceTransformerEmbedder(name)
