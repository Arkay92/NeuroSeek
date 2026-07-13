# Changelog

## 0.1.6 - 2026-07-12

- Reworked retrieval around hybrid dense and BM25 candidate generation with RRF.
- Added indexed constraints, optional CrossEncoder reranking, and vectorized score fusion.
- Added contextual embeddings, versioned caches, tombstones, compaction, and calibration.
- Expanded retrieval benchmarks and regression coverage.

## 0.1.5 - 2026-07-12

- Added dense-only versus dense-plus-rules retrieval benchmarks.
- Added the visual retrieval architecture and benchmark documentation.
- Added GitHub Actions workflows for CI and trusted PyPI publishing.
- Added BM25 retrieval, reciprocal-rank fusion, metadata postings, and query constraints.
- Added optional CrossEncoder reranking and semantic-gated symbolic preferences.
- Vectorized score fusion and deferred explanation construction until after final ranking.
- Added batched indexing, tombstones, compaction, contextual embeddings, and versioned caches.
- Expanded benchmarks with ranking, safety, latency, throughput, memory, and fidelity metrics.

## 0.1.0 - 2026-07-12

- Initial neuro-symbolic retrieval engine, persistence, CLI, and integrations.
