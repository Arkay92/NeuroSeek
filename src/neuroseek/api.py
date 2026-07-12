from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from .config import NeuroSeekConfig
from .embeddings import create_embedder
from .indexes import create_index
from .indexes.numpy_flat import NumpyFlatIndex
from .models import Fact, Rule, SearchItem, SearchResult
from .retrieval import lexical_score, matches_filters, score_item
from .symbolic import FactStore, RuleEngine, RuleStore

class NeuroSymbolicIndex:
    """Small public facade for indexing, reasoning, persistence, and retrieval."""
    def __init__(self, embedding: str = "hash", vector_backend: str = "numpy-flat",
                 *, config: NeuroSeekConfig | None = None, dimensions: int = 384):
        self.config = config or NeuroSeekConfig(embedding=embedding, vector_backend=vector_backend, dimensions=dimensions)
        self.embedder = create_embedder(self.config.embedding, self.config.dimensions)
        self.config.dimensions = self.embedder.dimension
        self.vector_index = create_index(self.config.vector_backend, self.config.dimensions)
        self.records: dict[str, SearchItem] = {}
        self.facts, self.rules = FactStore(), RuleStore()
        self.rule_engine = RuleEngine(self.facts, self.rules, self.config.strict_required_rules)

    def add(self, id: str, text: str, metadata: dict[str, Any] | None = None,
            embedding: list[float] | None = None) -> SearchItem:
        item = SearchItem(id=id, text=text, metadata=metadata or {}, embedding=embedding)
        vector = self.embedder.encode([text]) if embedding is None else __import__("numpy").asarray([embedding], dtype="float32")
        self.vector_index.add([id], vector); self.records[id] = item; return item

    def add_many(self, items: Iterable[SearchItem | dict[str, Any]]) -> None:
        parsed = [x if isinstance(x, SearchItem) else SearchItem.model_validate(x) for x in items]
        if not parsed: return
        vectors = self.embedder.encode([x.text for x in parsed])
        self.vector_index.add([x.id for x in parsed], vectors)
        self.records.update({x.id: x for x in parsed})

    def remove(self, ids: str | Iterable[str]) -> None:
        values = [ids] if isinstance(ids, str) else list(ids)
        self.vector_index.remove(values)
        for id in values: self.records.pop(id, None)

    def _contradictions(self, item: SearchItem) -> list[str]:
        document = str(item.metadata.get("document_id", item.id)); output = []
        for fact in self.facts.find(subject=document):
            opposites = [x for x in self.facts.find(predicate=fact.predicate) if x.subject != document and x.object != fact.object]
            output.extend(f"{fact.predicate}: {fact.object!r} conflicts with {x.object!r}" for x in opposites)
        return output

    def search(self, query: str, *, top_k: int = 10, candidate_k: int = 100,
               filters: dict[str, Any] | None = None, goals: list[str] | None = None,
               context: dict[str, Any] | None = None, explain: bool = True) -> list[SearchResult]:
        del context
        ids, scores = self.vector_index.search(self.embedder.encode([query]), min(candidate_k, len(self.records)))
        candidates = [(self.records[id], float(scores[0][pos])) for pos, id in enumerate(ids[0])]
        candidates = [(x, s) for x, s in candidates if matches_filters(x, filters, self.rule_engine)]
        doc_counts = Counter(str(x.metadata.get("claim", x.metadata.get("document_id", x.id))) for x, _ in candidates)
        results = []
        for item, semantic in candidates:
            evaluation = self.rule_engine.evaluate(item, goals)
            if not evaluation.accepted: continue
            key = str(item.metadata.get("claim", item.metadata.get("document_id", item.id)))
            evidence = min(1.0, doc_counts[key] / 2)
            results.append(score_item(item, semantic, lexical_score(query, item.text), evaluation,
                                      evidence, self._contradictions(item), self.config, explain))
        return sorted(results, key=lambda x: (x.score, x.confidence), reverse=True)[:top_k]

    def save(self, directory: str | Path) -> None:
        path = Path(directory); path.mkdir(parents=True, exist_ok=True)
        payload = {"config": self.config.model_dump(), "records": [x.model_dump() for x in self.records.values()],
                   "facts": [x.model_dump() for x in self.facts], "rules": [x.model_dump() for x in self.rules]}
        (path / "index.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        (path / "manifest.json").write_text(json.dumps({"schema_version": 1, "record_count": len(self.records),
            "index_backend": self.config.vector_backend, "dimensions": self.config.dimensions,
            "embedding_backend": self.config.embedding}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "NeuroSymbolicIndex":
        data = json.loads((Path(directory) / "index.json").read_text(encoding="utf-8"))
        obj = cls(config=NeuroSeekConfig.model_validate(data["config"])); obj.add_many(data["records"])
        for fact in data["facts"]: obj.facts.add(Fact.model_validate(fact))
        for rule in data["rules"]: obj.rules.add(Rule.model_validate(rule))
        return obj

