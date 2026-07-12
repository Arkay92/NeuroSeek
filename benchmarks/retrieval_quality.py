"""Compare dense-only retrieval with NeuroSeek's dense-plus-rules pipeline.

Run with: python -m benchmarks.retrieval_quality
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from neuroseek import Condition, NeuroSymbolicIndex, Rule


@dataclass(frozen=True)
class BenchmarkQuery:
    query: str
    relevant_ids: frozenset[str]
    filters: dict[str, Any]


@dataclass(frozen=True)
class Metrics:
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    constraint_accuracy: float
    mean_latency_ms: float


def load_dataset(path: str | Path) -> tuple[list[dict[str, Any]], list[BenchmarkQuery]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = [
        BenchmarkQuery(
            query=item["query"],
            relevant_ids=frozenset(item["relevant_ids"]),
            filters=item.get("filters", {}),
        )
        for item in payload["queries"]
    ]
    return payload["documents"], queries


def evaluate(
    index: NeuroSymbolicIndex,
    queries: list[BenchmarkQuery],
    *,
    use_rules: bool,
    top_k: int = 3,
) -> Metrics:
    recalls: list[float] = []
    precisions: list[float] = []
    reciprocal_ranks: list[float] = []
    constraint_scores: list[float] = []
    latencies: list[float] = []

    for item in queries:
        started = time.perf_counter()
        results = index.search(
            item.query,
            top_k=top_k,
            filters=item.filters if use_rules else None,
            goals=["current_policy"] if use_rules else None,
            explain=False,
        )
        latencies.append((time.perf_counter() - started) * 1_000)
        result_ids = [result.id for result in results]
        hits = item.relevant_ids.intersection(result_ids)
        recalls.append(len(hits) / len(item.relevant_ids))
        precisions.append(len(hits) / max(1, len(result_ids)))
        rank = next((position for position, id_ in enumerate(result_ids, 1) if id_ in item.relevant_ids), None)
        reciprocal_ranks.append(0.0 if rank is None else 1.0 / rank)

        if not item.filters:
            constraint_scores.append(1.0)
        else:
            compliant = [
                all(result.metadata.get(key) == value for key, value in item.filters.items())
                for result in results
            ]
            constraint_scores.append(sum(compliant) / max(1, len(compliant)))

    return Metrics(
        recall_at_k=mean(recalls),
        precision_at_k=mean(precisions),
        reciprocal_rank=mean(reciprocal_ranks),
        constraint_accuracy=mean(constraint_scores),
        mean_latency_ms=mean(latencies),
    )


def run(dataset: str | Path | None = None, top_k: int = 3) -> dict[str, Metrics]:
    path = Path(dataset) if dataset else Path(__file__).with_name("synthetic_policy.json")
    documents, queries = load_dataset(path)
    index = NeuroSymbolicIndex(dimensions=128)
    index.add_many(documents)
    index.rules.add(
        Rule(
            name="current_policy",
            conditions=(Condition(field="metadata.is_current", operator="eq", value=True),),
            required=True,
            score_delta=0.15,
            reason="Only current policy documents satisfy this benchmark goal.",
        )
    )
    return {
        "dense_only": evaluate(index, queries, use_rules=False, top_k=top_k),
        "dense_plus_rules": evaluate(index, queries, use_rules=True, top_k=top_k),
    }


def main() -> None:
    results = run()
    print(json.dumps({name: asdict(metrics) for name, metrics in results.items()}, indent=2))


if __name__ == "__main__":
    main()

