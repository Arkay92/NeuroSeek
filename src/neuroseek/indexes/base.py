from __future__ import annotations
from pathlib import Path
from typing import Protocol
import numpy as np

class VectorIndex(Protocol):
    dimension: int
    def add(self, ids: list[str], vectors: np.ndarray) -> None: ...
    def search(self, queries: np.ndarray, top_k: int) -> tuple[list[list[str]], np.ndarray]: ...
    def remove(self, ids: list[str]) -> None: ...
    def save(self, path: str | Path) -> None: ...

def create_index(backend: str, dimension: int) -> VectorIndex:
    if backend == "numpy-flat":
        from .numpy_flat import NumpyFlatIndex
        return NumpyFlatIndex(dimension)
    from .faiss import FaissIndex
    factory = {"faiss-flat": "Flat", "faiss-hnsw": "HNSW32", "faiss-ivf": "IVF256,Flat",
               "faiss-ivfpq": "IVF256,PQ16"}.get(backend, backend.removeprefix("faiss:"))
    return FaissIndex(dimension, factory)

