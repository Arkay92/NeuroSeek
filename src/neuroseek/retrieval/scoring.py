import re
from neuroseek.config import NeuroSeekConfig
from neuroseek.models import ScoreContribution, SearchExplanation, SearchItem, SearchResult
from neuroseek.symbolic import Evaluation

def lexical_score(query: str, text: str) -> float:
    q, t = set(re.findall(r"\w+", query.lower())), set(re.findall(r"\w+", text.lower()))
    return len(q & t) / len(q) if q else 0.0

def score_item(item: SearchItem, semantic: float, lexical: float, symbolic: Evaluation,
               evidence: float, contradictions: list[str], config: NeuroSeekConfig, explain: bool) -> SearchResult:
    w = config.weights; hierarchy = min(1.0, len(item.metadata.get("hierarchy", [])) / 3) if item.metadata.get("hierarchy") else 0.0
    trust = float(item.metadata.get("trust", item.metadata.get("source_trust", 0.5)))
    values = {"semantic": max(0.0, semantic), "lexical": lexical, "symbolic": symbolic.score,
              "hierarchy": hierarchy, "trust": trust, "evidence": evidence}
    contributions = [ScoreContribution(name=k, value=v, weight=getattr(w, k), contribution=v*getattr(w, k)) for k, v in values.items()]
    penalty = config.contradiction_penalty * min(1, len(contradictions)) + config.uncertainty_penalty
    score = max(0.0, min(1.0, sum(x.contribution for x in contributions) - penalty))
    extraction = float(item.metadata.get("extraction_confidence", 0.75)); completeness = min(1.0, len(item.metadata)/5)
    confidence = max(0.0, min(1.0, .25*extraction + .2*trust + .2*evidence + .15*(not contradictions) + .1*completeness + .1*float(item.metadata.get("recency_confidence", .5)) - penalty))
    explanation = SearchExplanation(semantic_matches=[item.text[:160]], matched_rules=symbolic.matched,
        rejected_rules=symbolic.rejected, contributions=contributions, provenance=[item.metadata], contradictions=contradictions) if explain else None
    return SearchResult(id=item.id, text=item.text, score=score, semantic_score=semantic,
        lexical_score=lexical, symbolic_score=symbolic.score, confidence=confidence, metadata=item.metadata, explanation=explanation)

