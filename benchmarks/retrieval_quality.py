"""Benchmark dense, hybrid, and hybrid-plus-rules retrieval.

Run with: python -m benchmarks.retrieval_quality
"""
from __future__ import annotations

import json
import math
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from neuroseek import Condition, NeuroSymbolicIndex, Rule


@dataclass(frozen=True)
class BenchmarkQuery:
    query: str
    relevant_ids: frozenset[str]
    forbidden_ids: frozenset[str]
    filters: dict[str, Any]
    suite: str


@dataclass(frozen=True)
class Metrics:
    recall_at_1: float
    recall_at_3: float
    recall_at_10: float
    precision_at_3: float
    reciprocal_rank: float
    ndcg_at_10: float
    constraint_accuracy: float
    forbidden_result_rate: float
    explanation_fidelity: float
    p50_latency_ms: float
    p95_latency_ms: float
    indexing_records_per_second: float
    memory_bytes_per_record: float


def load_dataset(path: str | Path) -> tuple[list[dict[str, Any]], list[BenchmarkQuery]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = [BenchmarkQuery(
        query=item["query"], relevant_ids=frozenset(item["relevant_ids"]),
        forbidden_ids=frozenset(item.get("forbidden_ids", [])), filters=item.get("filters", {}),
        suite=item.get("suite", "general"),
    ) for item in payload["queries"]]
    return payload["documents"], queries


def _recall(ids: list[str], relevant: frozenset[str], k: int) -> float:
    return len(set(ids[:k]) & relevant) / max(1, len(relevant))


def _ndcg(ids: list[str], relevant: frozenset[str], k: int = 10) -> float:
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, id_ in enumerate(ids[:k], 1) if id_ in relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def _build(documents: list[dict[str, Any]]) -> tuple[NeuroSymbolicIndex, float, float]:
    tracemalloc.start(); started = time.perf_counter()
    index = NeuroSymbolicIndex(dimensions=128)
    index.add_many(documents, batch_size=256)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    index.rules.add(Rule(
        name="current_policy",
        conditions=(Condition(field="metadata.is_current", operator="eq", value=True),),
        required=True, score_delta=0.15, reason="Current documents are required.",
    ))
    return index, len(documents) / max(elapsed, 1e-12), peak / max(1, len(documents))


def evaluate(index: NeuroSymbolicIndex, queries: list[BenchmarkQuery], *, mode: str,
             indexing_rps: float, memory_per_record: float) -> Metrics:
    values: dict[str, list[float]] = {key: [] for key in (
        "r1", "r3", "r10", "p3", "mrr", "ndcg", "constraints", "forbidden", "fidelity", "latency"
    )}
    use_sparse, use_rules = mode != "dense_only", mode == "hybrid_plus_rules"
    for query in queries:
        started = time.perf_counter()
        results = index.search(
            query.query, top_k=10, candidate_k=100,
            filters=query.filters if use_rules else None,
            goals=["current_policy"] if use_rules else None,
            explain=True, use_sparse=use_sparse, use_rules=use_rules,
            extract_query_constraints=use_rules,
        )
        values["latency"].append((time.perf_counter() - started) * 1000)
        ids = [result.id for result in results]
        values["r1"].append(_recall(ids, query.relevant_ids, 1))
        values["r3"].append(_recall(ids, query.relevant_ids, 3))
        values["r10"].append(_recall(ids, query.relevant_ids, 10))
        values["p3"].append(len(set(ids[:3]) & query.relevant_ids) / max(1, min(3, len(ids))))
        rank = next((rank for rank, id_ in enumerate(ids, 1) if id_ in query.relevant_ids), None)
        values["mrr"].append(0.0 if rank is None else 1.0 / rank)
        values["ndcg"].append(_ndcg(ids, query.relevant_ids))
        compliant = [all(result.metadata.get(k) == v for k, v in query.filters.items()) for result in results]
        values["constraints"].append(sum(compliant) / max(1, len(compliant)))
        values["forbidden"].append(sum(id_ in query.forbidden_ids for id_ in ids) / max(1, len(ids)))
        faithful = [
            result.explanation is not None
            and abs(sum(c.contribution for c in result.explanation.contributions)
                    - index.config.contradiction_penalty * min(1, len(result.explanation.contradictions))
                    - result.score) < 1e-5
            for result in results
        ]
        values["fidelity"].append(sum(faithful) / max(1, len(faithful)))
    return Metrics(
        recall_at_1=mean(values["r1"]), recall_at_3=mean(values["r3"]),
        recall_at_10=mean(values["r10"]), precision_at_3=mean(values["p3"]),
        reciprocal_rank=mean(values["mrr"]), ndcg_at_10=mean(values["ndcg"]),
        constraint_accuracy=mean(values["constraints"]), forbidden_result_rate=mean(values["forbidden"]),
        explanation_fidelity=mean(values["fidelity"]), p50_latency_ms=float(np.percentile(values["latency"], 50)),
        p95_latency_ms=float(np.percentile(values["latency"], 95)),
        indexing_records_per_second=indexing_rps, memory_bytes_per_record=memory_per_record,
    )


def run(dataset: str | Path | None = None, top_k: int | None = None) -> dict[str, Metrics]:
    del top_k  # Retained for compatibility; the expanded suite reports fixed @1/@3/@10 metrics.
    path = Path(dataset) if dataset else Path(__file__).with_name("synthetic_policy.json")
    documents, queries = load_dataset(path)
    index, throughput, memory = _build(documents)
    return {mode: evaluate(index, queries, mode=mode, indexing_rps=throughput, memory_per_record=memory)
            for mode in ("dense_only", "hybrid", "hybrid_plus_rules")}


def main() -> None:
    print(json.dumps({name: asdict(metrics) for name, metrics in run().items()}, indent=2))


if __name__ == "__main__": main()
