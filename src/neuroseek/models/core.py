from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

Scalar = str | int | float | bool

class SearchItem(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None

class Fact(BaseModel):
    subject: str
    predicate: str
    object: Scalar
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    provenance: dict[str, Any] = Field(default_factory=dict)

class Condition(BaseModel, frozen=True):
    field: str
    operator: Literal["eq", "neq", "gt", "gte", "lt", "lte", "in", "contains",
                      "exists", "before", "after", "matches", "related_to"] = "eq"
    value: Any = None

class Rule(BaseModel, frozen=True):
    name: str
    conditions: tuple[Condition, ...]
    score_delta: float = 0.0
    required: bool = False
    reason: str = ""
    produces: Fact | None = None

class ScoreContribution(BaseModel):
    name: str
    value: float
    weight: float
    contribution: float
    reason: str = ""

class EvidenceEdge(BaseModel):
    source: str
    relation: str
    target: str
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    provenance: dict[str, Any] = Field(default_factory=dict)

class SearchExplanation(BaseModel):
    semantic_matches: list[str] = Field(default_factory=list)
    matched_rules: list[str] = Field(default_factory=list)
    rejected_rules: list[str] = Field(default_factory=list)
    contributions: list[ScoreContribution] = Field(default_factory=list)
    provenance: list[dict[str, Any]] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)

class SearchResult(BaseModel):
    id: str
    text: str
    score: float
    semantic_score: float
    lexical_score: float = 0.0
    symbolic_score: float
    confidence: float
    metadata: dict[str, Any]
    explanation: SearchExplanation | None = None

