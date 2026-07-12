# NeuroSeek

<p align="center">
  Explainable neuro-symbolic search for Python and trustworthy RAG pipelines.
</p>

<p align="center">
  <img width="256" height="256" alt="NeuroSeek logo" src="https://raw.githubusercontent.com/Arkay92/NeuroSeek/refs/heads/main/neuroseek.png" />
</p>

<p align="center">
  <a href="https://github.com/Arkay92/NeuroSeek/actions/workflows/publish.yml"><img alt="Publish" src="https://github.com/Arkay92/NeuroSeek/actions/workflows/publish.yml/badge.svg" /></a>
  <a href="https://pypi.org/project/neuroseek/"><img alt="PyPI" src="https://img.shields.io/pypi/v/neuroseek.svg" /></a>
  <img alt="Python" src="https://img.shields.io/pypi/pyversions/neuroseek.svg" />
  <img alt="Downloads" src="https://img.shields.io/pypi/dm/neuroseek.svg" />
  <img alt="License" src="https://img.shields.io/pypi/l/neuroseek.svg" />
</p>

> **Package name:** `neuroseek`  
> **Project name:** NeuroSeek  
> **Install:** `pip install neuroseek`  
> **Import:** `from neuroseek import NeuroSymbolicIndex`

**NeuroSeek** combines vector similarity with lexical relevance, typed facts, symbolic
rules, metadata constraints, hierarchy, source trust, evidence support, and contradiction
penalties. It returns validated result models with separate relevance and confidence scores
so a mathematically close chunk does not silently override the user's actual constraints.

- Deterministic local hash embeddings and exact NumPy search by default.
- Optional Sentence Transformers, OpenAI embeddings, and FAISS indexes.
- Typed facts and constrained, explainable scoring rules.
- Metadata, relationship, regular-expression, and temporal operators.
- Required rules and query-specific symbolic goals.
- Independent confidence scoring and contradiction diagnostics.
- Complete score attribution and source provenance for every result.
- JSON snapshots and an optional SQLite record store.
- Python API, CLI, and FastAPI application factory.
- DocGun, LangChain, and LlamaIndex integrations.
- Dependency-light core with heavyweight backends kept optional.

---

## Before / After

```python
from neuroseek import NeuroSymbolicIndex

index = NeuroSymbolicIndex()
index.add(
    id="notice-period",
    text="Employees must provide four weeks written notice.",
    metadata={"document_type": "contract", "trust": 0.95},
)

result = index.search("How much notice must I give?")[0]

print(result.text)
print(result.score)
print(result.confidence)
```

Example output:

```text
Employees must provide four weeks written notice.
0.864
0.835
```

With `explain=True`—the default—each result includes semantic, lexical, symbolic,
hierarchy, trust, and evidence contributions alongside matched rules, rejected rules,
provenance, and contradictions.

---

## Why Neuro-Symbolic Search?

Dense search can return a semantically similar result that is obsolete, applies to the
wrong user, comes from an untrusted source, or contradicts current policy. NeuroSeek makes
those constraints part of retrieval rather than leaving them for the application to infer:

```text
Query
  -> Create a semantic query vector
  -> Generate vector candidates
  -> Apply metadata constraints
  -> Evaluate required and scoring rules
  -> Calculate lexical relevance
  -> Measure hierarchy, trust, and evidence support
  -> Detect conflicting facts
  -> Fuse relevance and calculate confidence separately
  -> Return ranked results with a complete explanation
```

The default fused score is 50% semantic, 10% lexical, 15% symbolic, 8% hierarchy,
7% trust, and 10% evidence support, minus configurable contradiction and uncertainty
penalties. Every weight can be replaced through `NeuroSeekConfig`.

### Retrieval architecture

```mermaid
flowchart LR
    Q[Query] --> N[Neural path]
    Q --> S[Symbolic path]
    N --> E[Query embedding]
    E --> V[Vector candidates]
    S --> M[Metadata constraints]
    S --> F[Facts and rules]
    V --> H[Hybrid scoring]
    M --> H
    F --> H
    H --> C[Confidence and contradiction checks]
    C --> R[Ranked results]
    C --> X[Explanations and provenance]
```

The neural path finds semantically relevant candidates. The symbolic path determines
whether those candidates satisfy explicit facts and constraints. Hybrid scoring combines
both paths before confidence, contradiction, and explanation processing.

---

## Install

```bash
pip install neuroseek
```

For accelerated FAISS indexes:

```bash
pip install "neuroseek[faiss]"
```

For neural embedding models or DocGun ingestion:

```bash
pip install "neuroseek[embeddings]"
pip install "neuroseek[docgun]"
```

For the complete optional toolset:

```bash
pip install "neuroseek[all]"
```

For development:

```bash
pip install -e ".[dev,all]"
pytest -q
python -m build
```

---

## Quick Start

### Build an Index

```python
from neuroseek import NeuroSymbolicIndex

index = NeuroSymbolicIndex(
    embedding="hash",
    vector_backend="numpy-flat",
)

index.add(
    id="contract-12-termination",
    text="Employees must provide four weeks written notice.",
    metadata={
        "document_id": "contract-12",
        "document_type": "employment_contract",
        "section": "Termination",
        "is_current": True,
        "trust": 0.95,
    },
)
```

### Add Symbolic Rules

```python
from neuroseek import Condition, Rule

index.rules.add(Rule(
    name="prefer_current_policy",
    conditions=(
        Condition(field="metadata.document_type", operator="eq", value="employment_contract"),
        Condition(field="metadata.is_current", operator="eq", value=True),
    ),
    score_delta=0.15,
    reason="Current employment contracts are preferred.",
))
```

Required rules reject candidates that do not satisfy their conditions:

```python
index.rules.add(Rule(
    name="current_only",
    conditions=(Condition(field="metadata.is_current", operator="eq", value=True),),
    required=True,
))

results = index.search(
    "What is my notice period?",
    goals=["current_only"],
    explain=True,
)
```

### Add Facts and Relationships

```python
index.facts.add(
    "contract-12",
    "applies_to",
    "employee-robert",
)

index.rules.add(Rule(
    name="user_relevant",
    conditions=(Condition(
        field="metadata.document_id",
        operator="related_to",
        value={"predicate": "applies_to", "object": "employee-robert"},
    ),),
    required=True,
))
```

Supported condition operators are `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`,
`contains`, `exists`, `before`, `after`, `matches`, and `related_to`.

---

## CLI

Create a local index:

```bash
neuroseek init .neuroseek
```

Index one or more text files:

```bash
neuroseek add .neuroseek ./documents --recursive --document-type policy
```

Search and print complete result models as JSON:

```bash
neuroseek search .neuroseek "What is the current policy?" --top-k 5 --explain
```

Add a fact:

```bash
neuroseek fact .neuroseek contract-12 applies_to employee-robert
```

Run a query benchmark from a JSON list:

```bash
neuroseek benchmark .neuroseek benchmark/queries.json
```

---

## Backends

| Capability | Core default | Optional backends |
|---|---|---|
| Embeddings | Deterministic signed feature hashing | Sentence Transformers, OpenAI |
| Vector index | NumPy exact cosine search | FAISS Flat, HNSW, IVF, IVF-PQ |
| Records | In-memory with JSON snapshots | SQLite record store |
| Rules | Constrained typed conditions | Relationship and temporal predicates |
| API | Python API and CLI | FastAPI application factory |
| Ecosystem | Native document records | DocGun, LangChain, LlamaIndex |

### Neural embeddings and FAISS

```python
from neuroseek import NeuroSymbolicIndex

index = NeuroSymbolicIndex(
    embedding="sentence-transformers/all-MiniLM-L6-v2",
    vector_backend="faiss-hnsw",
)
```

FAISS vectors are L2-normalized and searched with inner product for cosine similarity.
The core package never installs FAISS or Torch unless their extras are explicitly selected.

---

## DocGun

DocGun handles quality-aware document ingestion; NeuroSeek preserves its document IDs,
element types, hierarchy, page locations, extraction confidence, and parser provenance for
retrieval:

```python
from docgun import ingest
from neuroseek import NeuroSymbolicIndex
from neuroseek.integrations.docgun import index_document

state = ingest("policy.pdf")
index = NeuroSymbolicIndex()

index_document(index, state.document)
results = index.search("What is the current expenses policy?")
```

This keeps the responsibilities explicit:

```text
DocGun      -> quality-aware document ingestion
NeuroSeek   -> constraint-aware, explainable retrieval
PaperTrail  -> application and interface
```

---

## Persistence

Save records, facts, rules, configuration, and a versioned manifest:

```python
index.save(".neuroseek")
```

Restore the index later:

```python
from neuroseek import NeuroSymbolicIndex

index = NeuroSymbolicIndex.load(".neuroseek")
```

The generated `manifest.json` records the schema version, backend, embedding dimensions,
embedding backend, and record count.

---

## Architecture

```text
src/neuroseek/
  __init__.py          # Small public API
  api.py               # NeuroSymbolicIndex facade
  config.py            # Validated configuration and score weights
  models/              # Records, facts, rules, results, and explanations
  embeddings/          # Hash, Sentence Transformers, and OpenAI backends
  indexes/             # NumPy and FAISS vector indexes
  symbolic/            # Fact store, rule store, and condition evaluation
  retrieval/           # Filtering and explainable score fusion
  inference/           # Lightweight evidence graph
  integrations/        # DocGun, FastAPI, LangChain, and LlamaIndex
  storage/             # SQLite record storage
  cli/                 # Command-line interface
tests/                 # Unit and integration tests
examples/              # Search, symbolic, and DocGun examples
CHANGELOG.md            # Release history
pyproject.toml          # Package metadata and dependency extras
```

---

## FastAPI

The optional application factory exposes health and search routes around an existing index:

```python
from neuroseek import NeuroSymbolicIndex
from neuroseek.integrations.fastapi import create_app

index = NeuroSymbolicIndex.load(".neuroseek")
app = create_app(index)
```

Run it with Uvicorn after installing `neuroseek[api]`.

---

## Development

```bash
pip install -e ".[dev,all]"
python -m pytest
ruff check .
python -m build
```

The test suite covers retrieval, symbolic constraints, explanations, persistence, batch
indexing, deletion, and the duck-typed DocGun adapter.

### Retrieval benchmark

The included synthetic policy benchmark compares dense-only retrieval with the same index
using required rules and metadata constraints:

```bash
python -m benchmarks.retrieval_quality
```

It reports Recall@k, Precision@k, reciprocal rank, symbolic constraint accuracy, and mean
query latency for both configurations. The dataset intentionally contains current, stale,
UK, and US policy variants so semantic similarity alone is not enough to select every
correct result. Replace `benchmarks/synthetic_policy.json` or call `run(path)` to evaluate
another corpus with the same schema.

---

## License

MIT

---

## Contributing

Contributions are welcome. Please include a minimal corpus or generated fixture, the
expected ranking and explanation, and a regression test for retrieval or reasoning changes.

---

## Citation

```bibtex
@software{NeuroSeek2026,
  title={NeuroSeek: Explainable Neuro-Symbolic Search for Python},
  author={Arkay92},
  url={https://github.com/Arkay92/NeuroSeek},
  year={2026},
  version={0.1.4},
}
```

---

## Acknowledgments

- [NumPy](https://numpy.org/) for the dependency-light exact vector backend.
- [FAISS](https://github.com/facebookresearch/faiss) for accelerated similarity search.
- [Sentence Transformers](https://www.sbert.net/) for neural embeddings and reranking tools.
- [Pydantic](https://docs.pydantic.dev/) for validated public models and configuration.
- [DocGun](https://github.com/Arkay92/DocGun) for quality-aware structured ingestion.
