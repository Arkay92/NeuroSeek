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

