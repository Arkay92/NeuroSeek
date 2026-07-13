import hashlib
import re
import numpy as np

class HashEmbedder:
    """Deterministic signed feature hashing; useful offline and in tests."""
    def __init__(self, dimension: int = 384): self.dimension = dimension
    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        del batch_size
        output = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = re.findall(r"[\w'-]+", text.lower())
            for token in tokens:
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                number = int.from_bytes(digest, "little")
                output[row, number % self.dimension] += 1 if number >> 63 else -1
            norm = np.linalg.norm(output[row])
            if norm: output[row] /= norm
        return output
