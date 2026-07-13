from pathlib import Path
import numpy as np

def select_faiss_factory(count: int, dimensions: int, memory_saving: bool = False) -> str:
    if count < 50_000: return "Flat"
    if count < 1_000_000: return "HNSW32"
    clusters = max(256, int(8 * count**0.5))
    return f"IVF{clusters},PQ{max(8, dimensions // 16)}" if memory_saving else f"IVF{clusters},Flat"

class FaissIndex:
    def __init__(self, dimension: int, factory: str = "Flat", *, ef_construction: int = 200, ef_search: int = 64):
        try: import faiss
        except ImportError as exc: raise ImportError("Install neuroseek[faiss]") from exc
        self.faiss, self.dimension, self.factory, self.ids = faiss, dimension, factory, []
        self.index = faiss.index_factory(dimension, factory, faiss.METRIC_INNER_PRODUCT)
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efConstruction = ef_construction
            self.index.hnsw.efSearch = ef_search
    def _rebuild(self, vectors: np.ndarray, ids: list[str]):
        self.index.reset()
        if vectors.size:
            self.faiss.normalize_L2(vectors)
            if not self.index.is_trained: self.index.train(vectors)
            self.index.add(vectors)
        self.ids = ids
    def add(self, ids: list[str], vectors: np.ndarray):
        old = self.reconstruct(); removal = set(ids)
        keep = [i for i, x in enumerate(self.ids) if x not in removal]
        merged = np.vstack((old[keep], vectors.astype("float32"))) if keep else vectors.astype("float32")
        self._rebuild(merged, [self.ids[i] for i in keep] + ids)
    def reconstruct(self):
        return np.vstack([self.index.reconstruct(i) for i in range(self.index.ntotal)]) if self.index.ntotal else np.empty((0, self.dimension), dtype="float32")
    def search(self, queries: np.ndarray, top_k: int):
        q = queries.astype("float32").copy(); self.faiss.normalize_L2(q)
        scores, positions = self.index.search(q, min(top_k, len(self.ids)))
        return [[self.ids[i] for i in row if i >= 0] for row in positions], scores
    def remove(self, ids: list[str]):
        removal = set(ids); vectors = self.reconstruct(); keep = [i for i, x in enumerate(self.ids) if x not in removal]
        self._rebuild(vectors[keep], [self.ids[i] for i in keep])
    def save(self, path: str | Path):
        self.faiss.write_index(self.index, str(path)); Path(str(path)+".ids").write_text("\n".join(self.ids))
