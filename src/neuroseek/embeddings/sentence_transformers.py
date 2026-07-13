import numpy as np

class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        try: from sentence_transformers import SentenceTransformer
        except ImportError as exc: raise ImportError("Install neuroseek[embeddings]") from exc
        self.model = SentenceTransformer(model)
        self.dimension = self.model.get_sentence_embedding_dimension()
    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True), dtype=np.float32)
