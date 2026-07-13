from __future__ import annotations
import json
from pathlib import Path
from pydantic import BaseModel, Field, model_validator

class ScoreWeights(BaseModel):
    semantic: float = 0.50
    lexical: float = 0.10
    symbolic: float = 0.15
    hierarchy: float = 0.08
    trust: float = 0.07
    evidence: float = 0.10

    @model_validator(mode="after")
    def valid_total(self) -> "ScoreWeights":
        if abs(sum(self.model_dump().values()) - 1.0) > 1e-6:
            raise ValueError("score weights must sum to 1.0")
        return self

class NeuroSeekConfig(BaseModel):
    embedding: str = "hash"
    dimensions: int = Field(384, gt=0)
    vector_backend: str = "numpy-flat"
    weights: ScoreWeights = Field(default_factory=ScoreWeights)
    contradiction_penalty: float = Field(0.20, ge=0)
    uncertainty_penalty: float = Field(0.0, ge=0)
    strict_required_rules: bool = True
    sparse_enabled: bool = True
    rrf_k: int = Field(60, gt=0)
    minimum_semantic_score: float = Field(0.0, ge=0.0, le=1.0)
    semantic_gate: float = Field(0.25, gt=0.0, le=1.0)
    rerank_candidates: int = Field(30, ge=0)
    query_cache_size: int = Field(256, ge=0)
    hard_constraint_confidence: float = Field(0.85, ge=0.0, le=1.0)
    contextual_embeddings: bool = True

    @classmethod
    def production(cls, **overrides) -> "NeuroSeekConfig":
        values = {"embedding": "BAAI/bge-small-en-v1.5", "vector_backend": "faiss-hnsw"}
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_file(cls, path: str | Path) -> "NeuroSeekConfig":
        text = Path(path).read_text(encoding="utf-8")
        if str(path).endswith((".yaml", ".yml")):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("Install PyYAML to read YAML configuration") from exc
            return cls.model_validate(yaml.safe_load(text))
        return cls.model_validate(json.loads(text))
