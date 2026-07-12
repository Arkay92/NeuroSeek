from neuroseek.models import EvidenceEdge

class EvidenceGraph:
    def __init__(self): self.edges: list[EvidenceEdge] = []
    def add(self, source: str, relation: str, target: str, confidence: float = 1.0, **provenance):
        edge = EvidenceEdge(source=source, relation=relation, target=target, confidence=confidence, provenance=provenance); self.edges.append(edge); return edge
    def neighbors(self, node: str, relation: str | None = None):
        return [e for e in self.edges if e.source == node and (relation is None or e.relation == relation)]
    def support(self, target: str):
        sources = {e.source for e in self.edges if e.target == target and e.relation == "supports"}
        return min(1.0, len(sources) / 2)

