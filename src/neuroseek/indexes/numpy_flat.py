from pathlib import Path
import numpy as np

class NumpyFlatIndex:
    def __init__(self, dimension: int):
        self.dimension, self.ids = dimension, []
        self.vectors = np.empty((0, dimension), dtype=np.float32)
    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        if vectors.shape != (len(ids), self.dimension): raise ValueError("invalid vector shape")
        self.remove(ids); self.ids.extend(ids)
        self.vectors = np.vstack((self.vectors, vectors.astype(np.float32)))
    def search(self, queries: np.ndarray, top_k: int):
        if not self.ids: return [[] for _ in queries], np.empty((len(queries), 0), dtype=np.float32)
        scores = queries @ self.vectors.T
        order = np.argsort(-scores, axis=1)[:, :top_k]
        return [[self.ids[i] for i in row] for row in order], np.take_along_axis(scores, order, axis=1)
    def remove(self, ids: list[str]) -> None:
        removal = set(ids); keep = [i for i, x in enumerate(self.ids) if x not in removal]
        self.ids = [self.ids[i] for i in keep]; self.vectors = self.vectors[keep]
    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, ids=np.asarray(self.ids), vectors=self.vectors)
    @classmethod
    def load(cls, path: str | Path) -> "NumpyFlatIndex":
        data = np.load(path); obj = cls(data["vectors"].shape[1])
        obj.ids, obj.vectors = data["ids"].tolist(), data["vectors"]; return obj

