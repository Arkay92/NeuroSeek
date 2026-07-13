from __future__ import annotations

import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .config import NeuroSeekConfig
from .embeddings import create_embedder
from .indexes import create_index
from .models import (
    AddReport, Fact, QueryConstraint, Rule, ScoreContribution, SearchExplanation,
    SearchItem, SearchResult,
)
from .retrieval.constraints import extract_constraints
from .retrieval.metadata import MetadataPostings
from .retrieval.sparse import BM25Index, normalize_bm25, reciprocal_rank_fusion
from .symbolic import FactStore, RuleEngine, RuleStore
from .symbolic import Evaluation


@dataclass(slots=True)
class Candidate:
    id: str
    semantic: float = 0.0
    lexical: float = 0.0
    symbolic: float = 0.0
    hierarchy: float = 0.0
    trust: float = 0.5
    evidence: float = 0.0
    penalty: float = 0.0
    fusion: float = 0.0
    reranker: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    matched: list[str] | None = None
    rejected: list[str] | None = None
    contradictions: list[str] | None = None


class NeuroSymbolicIndex:
    """Hybrid dense/sparse retrieval with hard rules and explainable score fusion."""

    def __init__(
        self,
        embedding: str = "hash",
        vector_backend: str = "numpy-flat",
        *,
        config: NeuroSeekConfig | None = None,
        dimensions: int = 384,
        reranker: Any | None = None,
        embedding_backend: str | None = None,
        embedding_model: str | None = None,
    ):
        if embedding_backend:
            embedding = "hash" if embedding_backend == "hash" else (embedding_model or embedding_backend)
        self.config = config or NeuroSeekConfig(
            embedding=embedding, vector_backend=vector_backend, dimensions=dimensions
        )
        self.embedder = create_embedder(self.config.embedding, self.config.dimensions)
        self.config.dimensions = self.embedder.dimension
        self.vector_index = create_index(self.config.vector_backend, self.config.dimensions)
        self.sparse_index = BM25Index()
        self.metadata_index = MetadataPostings()
        self.records: dict[str, SearchItem] = {}
        self.deleted_ids: set[str] = set()
        self.facts, self.rules = FactStore(), RuleStore()
        self.rule_engine = RuleEngine(self.facts, self.rules, self.config.strict_required_rules)
        self.reranker = reranker
        self.index_version = 0
        self._embedding_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._result_cache: OrderedDict[tuple[Any, ...], list[SearchResult]] = OrderedDict()

    @staticmethod
    def _embedding_text(item: SearchItem) -> str:
        metadata = item.metadata
        hierarchy = metadata.get("hierarchy", [])
        if isinstance(hierarchy, str):
            hierarchy = [hierarchy]
        parts = [
            f"Document: {metadata.get('source_name', metadata.get('document_id', ''))}",
            f"Identifier: {metadata.get('policy_id', metadata.get('external_id', ''))}",
            f"Section: {' > '.join(map(str, hierarchy))}",
            f"Type: {metadata.get('document_type', '')}",
            f"Content: {item.text}",
        ]
        return "\n".join(part for part in parts if not part.endswith(": "))

    def _clear_caches(self) -> None:
        self._embedding_cache.clear()
        self._result_cache.clear()

    def _query_vector(self, query: str) -> np.ndarray:
        normalized = " ".join(query.casefold().split())
        cached = self._embedding_cache.get(normalized)
        if cached is not None:
            self._embedding_cache.move_to_end(normalized)
            return cached.copy()
        vector = self.embedder.encode([query], batch_size=1)
        if self.config.query_cache_size:
            self._embedding_cache[normalized] = vector.copy()
            while len(self._embedding_cache) > self.config.query_cache_size:
                self._embedding_cache.popitem(last=False)
        return vector

    def add(
        self, id: str, text: str, metadata: dict[str, Any] | None = None,
        embedding: list[float] | None = None,
    ) -> SearchItem:
        item = SearchItem(id=id, text=text, metadata=metadata or {}, embedding=embedding)
        self.add_many([item])
        return item

    def add_many(
        self, items: Sequence[SearchItem | dict[str, Any]] | Iterable[SearchItem | dict[str, Any]],
        *, batch_size: int = 256,
    ) -> AddReport:
        parsed = [item if isinstance(item, SearchItem) else SearchItem.model_validate(item) for item in items]
        if not parsed:
            return AddReport(added=0)
        # Last occurrence wins, allowing validation and deduplication in one pass.
        unique = {item.id: item for item in parsed}
        prepared = list(unique.values())
        replaced = sum(id_ in self.records for id_ in unique)
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            texts = [self._embedding_text(item) if self.config.contextual_embeddings else item.text for item in batch]
            supplied = all(item.embedding is not None for item in batch)
            vectors = (
                np.asarray([item.embedding for item in batch], dtype=np.float32)
                if supplied else self.embedder.encode(texts, batch_size=batch_size)
            )
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            np.divide(vectors, np.maximum(norms, 1e-12), out=vectors)
            self.vector_index.add([item.id for item in batch], vectors)
            self.sparse_index.add_many([(item.id, self._embedding_text(item)) for item in batch])
            self.metadata_index.add_many(batch)
            self.records.update({item.id: item for item in batch})
            self.deleted_ids.difference_update(item.id for item in batch)
        self.index_version += 1
        self._clear_caches()
        return AddReport(added=len(prepared) - replaced, replaced=replaced, skipped=len(parsed) - len(prepared))

    def remove(self, ids: str | Iterable[str]) -> None:
        """Tombstone records; vector compaction is explicit to avoid HNSW rebuilds."""
        values = [ids] if isinstance(ids, str) else list(ids)
        self.deleted_ids.update(id_ for id_ in values if id_ in self.records)
        self.sparse_index.remove(values)
        self.metadata_index.remove(values)
        self.index_version += 1
        self._clear_caches()

    def compact(self) -> None:
        active = [item for id_, item in self.records.items() if id_ not in self.deleted_ids]
        self.vector_index = create_index(self.config.vector_backend, self.config.dimensions)
        self.sparse_index, self.metadata_index = BM25Index(), MetadataPostings()
        self.records = {}
        self.deleted_ids = set()
        self.add_many(active)

    def _constraints(
        self, query: str, filters: dict[str, Any] | None,
        constraints: list[QueryConstraint] | None,
    ) -> tuple[dict[str, Any], list[QueryConstraint]]:
        extracted = constraints if constraints is not None else extract_constraints(query)
        hard = dict(filters or {})
        for constraint in extracted:
            if (constraint.mode == "hard"
                    and constraint.confidence >= self.config.hard_constraint_confidence
                    and self.metadata_index.contains(constraint.field, constraint.value)):
                hard.setdefault(constraint.field, constraint.value)
        return hard, extracted

    def _contradictions(self, item: SearchItem, allowed_ids: set[str]) -> list[str]:
        document = str(item.metadata.get("document_id", item.id))
        context_fields = ("region", "jurisdiction", "topic", "document_type")
        output: list[str] = []
        for fact in self.facts.find(subject=document):
            for other in self.facts.find(predicate=fact.predicate):
                other_item = next((x for x in self.records.values() if str(x.metadata.get("document_id", x.id)) == other.subject), None)
                same_context = other_item is not None and all(
                    item.metadata.get(field) == other_item.metadata.get(field)
                    for field in context_fields
                    if field in item.metadata and field in other_item.metadata
                )
                if other.subject != document and other.object != fact.object and same_context and other_item.id in allowed_ids:
                    output.append(f"{fact.predicate}: {fact.object!r} conflicts with {other.object!r}")
        return output

    def search(
        self, query: str, *, top_k: int = 10, candidate_k: int = 100,
        filters: dict[str, Any] | None = None, goals: list[str] | None = None,
        context: dict[str, Any] | None = None, constraints: list[QueryConstraint] | None = None,
        explain: bool = True, use_sparse: bool | None = None, use_rules: bool = True,
        extract_query_constraints: bool = True,
    ) -> list[SearchResult]:
        del context
        requested_constraints = constraints if extract_query_constraints else []
        hard_filters, extracted = self._constraints(query, filters, requested_constraints)
        cache_key = (
            " ".join(query.casefold().split()), top_k, candidate_k,
            json.dumps(hard_filters, sort_keys=True, default=str), tuple(goals or ()), explain,
            self.index_version, self.rules.version, self.facts.version, use_sparse, use_rules,
        )
        if cache_key in self._result_cache:
            return [result.model_copy(deep=True) for result in self._result_cache[cache_key]]

        active_ids = set(self.records) - self.deleted_ids
        allowed_ids = self.metadata_index.allowed(hard_filters, active_ids) if hard_filters else active_ids
        if not allowed_ids:
            return []

        dense_ids, dense_scores = self.vector_index.search(
            self._query_vector(query), min(max(candidate_k * 2, candidate_k), len(self.records))
        )
        dense = [(id_, float(dense_scores[0][rank])) for rank, id_ in enumerate(dense_ids[0]) if id_ in allowed_ids][:candidate_k]
        sparse_enabled = self.config.sparse_enabled if use_sparse is None else use_sparse
        sparse = self.sparse_index.search(query, candidate_k, allowed_ids) if sparse_enabled else []
        fused = reciprocal_rank_fusion([[id_ for id_, _ in dense], [id_ for id_, _ in sparse]], self.config.rrf_k)
        dense_map, sparse_map = dict(dense), dict(sparse)
        dense_ranks = {id_: rank for rank, (id_, _) in enumerate(dense, 1)}
        sparse_ranks = {id_: rank for rank, (id_, _) in enumerate(sparse, 1)}

        compact: list[Candidate] = []
        for id_, fusion in sorted(fused.items(), key=lambda pair: pair[1], reverse=True)[:candidate_k]:
            semantic = max(0.0, min(1.0, (dense_map.get(id_, -1.0) + 1.0) / 2.0))
            if id_ not in sparse_map and semantic < self.config.minimum_semantic_score:
                continue
            evaluation = self.rule_engine.evaluate(self.records[id_], goals) if use_rules else Evaluation(True, 0.5, [], [])
            if not evaluation.accepted:
                continue
            item = self.records[id_]
            compact.append(Candidate(
                id=id_, semantic=semantic, lexical=normalize_bm25(sparse_map.get(id_, 0.0)),
                symbolic=evaluation.score, hierarchy=min(1.0, len(item.metadata.get("hierarchy", [])) / 3) if item.metadata.get("hierarchy") else 0.0,
                trust=float(item.metadata.get("trust", item.metadata.get("source_trust", 0.5))),
                fusion=fusion, dense_rank=dense_ranks.get(id_), sparse_rank=sparse_ranks.get(id_),
                matched=evaluation.matched, rejected=evaluation.rejected,
            ))
        if not compact:
            return []

        # Cross-encoder is deliberately restricted to already eligible candidates.
        if self.reranker and self.config.rerank_candidates:
            window = compact[: self.config.rerank_candidates]
            scores = self.reranker.score(query, [self.records[c.id].text for c in window])
            for candidate, score in zip(window, scores):
                candidate.reranker = max(0.0, min(1.0, float(score)))
                candidate.semantic = candidate.reranker

        sources_by_claim: dict[str, set[str]] = defaultdict(set)
        for candidate in compact:
            item = self.records[candidate.id]
            claim = str(item.metadata.get("claim", candidate.id))
            source = str(item.metadata.get("document_id", item.metadata.get("source_name", candidate.id)))
            sources_by_claim[claim].add(source)
        for candidate in compact:
            item = self.records[candidate.id]
            claim = str(item.metadata.get("claim", candidate.id))
            candidate.evidence = min(1.0, len(sources_by_claim[claim]) / 2.0)
            candidate.contradictions = self._contradictions(item, allowed_ids)
            candidate.penalty = self.config.contradiction_penalty * min(1, len(candidate.contradictions)) + self.config.uncertainty_penalty

        # Rules refine relevance; their contribution is gated by semantic relevance.
        semantic = np.asarray([c.semantic for c in compact], dtype=np.float32)
        symbolic = np.asarray([c.symbolic for c in compact], dtype=np.float32)
        symbolic *= np.minimum(1.0, semantic / self.config.semantic_gate)
        features = np.column_stack((
            semantic, [c.lexical for c in compact], symbolic, [c.hierarchy for c in compact],
            [c.trust for c in compact], [c.evidence for c in compact], [c.penalty for c in compact],
        )).astype(np.float32)
        weights = np.asarray([
            self.config.weights.semantic, self.config.weights.lexical, self.config.weights.symbolic,
            self.config.weights.hierarchy, self.config.weights.trust, self.config.weights.evidence, -1.0,
        ], dtype=np.float32)
        final_scores = np.clip(features @ weights, 0.0, 1.0)
        order = np.argsort(-final_scores)[:top_k]

        results: list[SearchResult] = []
        names = ("semantic", "lexical", "symbolic", "hierarchy", "trust", "evidence")
        for position in order:
            candidate, values = compact[int(position)], features[int(position)]
            item = self.records[candidate.id]
            contributions = [
                ScoreContribution(name=name, value=float(values[i]), weight=float(weights[i]), contribution=float(values[i] * weights[i]))
                for i, name in enumerate(names)
            ]
            explanation = None
            if explain:
                explanation = SearchExplanation(
                    semantic_matches=[item.text[:160]], matched_rules=candidate.matched or [],
                    rejected_rules=candidate.rejected or [], contributions=contributions,
                    provenance=[item.metadata], contradictions=candidate.contradictions or [],
                    dense_rank=candidate.dense_rank, sparse_rank=candidate.sparse_rank,
                    fusion_score=candidate.fusion,
                    applied_constraints=[f"{key}={value!r}" for key, value in hard_filters.items()],
                )
            completeness = min(1.0, len(item.metadata) / 5)
            confidence = np.clip(
                .25 * float(item.metadata.get("extraction_confidence", .75)) + .2 * candidate.trust
                + .2 * candidate.evidence + .15 * (not candidate.contradictions) + .1 * completeness
                + .1 * float(item.metadata.get("recency_confidence", .5)) - candidate.penalty, 0, 1,
            )
            results.append(SearchResult(
                id=item.id, text=item.text, score=float(final_scores[int(position)]),
                semantic_score=candidate.semantic, lexical_score=candidate.lexical,
                symbolic_score=float(symbolic[int(position)]), confidence=float(confidence),
                metadata=item.metadata, explanation=explanation,
            ))
        if self.config.query_cache_size:
            self._result_cache[cache_key] = [result.model_copy(deep=True) for result in results]
            while len(self._result_cache) > self.config.query_cache_size:
                self._result_cache.popitem(last=False)
        return results

    def save(self, directory: str | Path) -> None:
        path = Path(directory); path.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.config.model_dump(), "records": [item.model_dump() for item in self.records.values()],
            "deleted_ids": sorted(self.deleted_ids), "facts": [fact.model_dump() for fact in self.facts],
            "rules": [rule.model_dump() for rule in self.rules],
        }
        (path / "index.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        (path / "manifest.json").write_text(json.dumps({
            "schema_version": 2, "record_count": len(self.records) - len(self.deleted_ids),
            "index_backend": self.config.vector_backend, "dimensions": self.config.dimensions,
            "embedding_backend": self.config.embedding, "index_version": self.index_version,
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "NeuroSymbolicIndex":
        data = json.loads((Path(directory) / "index.json").read_text(encoding="utf-8"))
        obj = cls(config=NeuroSeekConfig.model_validate(data["config"])); obj.add_many(data["records"])
        obj.remove(data.get("deleted_ids", []))
        for fact in data["facts"]: obj.facts.add(Fact.model_validate(fact))
        for rule in data["rules"]: obj.rules.add(Rule.model_validate(rule))
        return obj
