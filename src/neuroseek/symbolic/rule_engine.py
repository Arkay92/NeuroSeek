from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from neuroseek.models import Condition, Rule, SearchItem
from .knowledge_base import FactStore, RuleStore

def resolve(item: SearchItem, field: str):
    value: Any = item
    for part in field.split("."):
        value = value.get(part) if isinstance(value, dict) else getattr(value, part, None)
    return value

@dataclass
class Evaluation:
    accepted: bool; score: float; matched: list[str]; rejected: list[str]

class RuleEngine:
    def __init__(self, facts: FactStore, rules: RuleStore, strict: bool = True): self.facts, self.rules, self.strict = facts, rules, strict
    def condition(self, item: SearchItem, c: Condition) -> bool:
        actual, expected, op = resolve(item, c.field), c.value, c.operator
        if op == "exists": return (actual is not None) == bool(expected if expected is not None else True)
        if op == "related_to":
            relation = expected if isinstance(expected, dict) else {"predicate": expected}
            return bool(self.facts.find(subject=str(actual), **relation))
        if op == "matches": return bool(re.search(str(expected), str(actual or "")))
        if op in ("before", "after"):
            left, right = datetime.fromisoformat(str(actual)), datetime.fromisoformat(str(expected))
            return left < right if op == "before" else left > right
        if op == "contains": return expected in actual if actual is not None else False
        if op == "in": return actual in expected
        return {"eq": actual == expected, "neq": actual != expected,
                "gt": actual is not None and actual > expected, "gte": actual is not None and actual >= expected,
                "lt": actual is not None and actual < expected, "lte": actual is not None and actual <= expected}[op]
    def evaluate(self, item: SearchItem, goals: list[str] | None = None) -> Evaluation:
        selected = [r for r in self.rules if not goals or r.name in goals or not r.required]
        matched, rejected, delta, accepted = [], [], 0.0, True
        for rule in selected:
            ok = all(self.condition(item, c) for c in rule.conditions)
            (matched if ok else rejected).append(rule.name)
            if ok: delta += rule.score_delta
            elif rule.required and self.strict: accepted = False
        return Evaluation(accepted, max(0.0, min(1.0, 0.5 + delta)), matched, rejected)

