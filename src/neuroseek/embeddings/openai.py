import numpy as np

class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dimension: int = 1536):
        try: from openai import OpenAI
        except ImportError as exc: raise ImportError("Install neuroseek[openai]") from exc
        self.client, self.model, self.dimension = OpenAI(), model, dimension
    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        del batch_size
        response = self.client.embeddings.create(model=self.model, input=texts, dimensions=self.dimension)
        vectors = np.asarray([x.embedding for x in response.data], dtype=np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        return vectors
