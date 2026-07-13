from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable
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

@dataclass(frozen=True, slots=True)
class CompiledCondition:
    condition: Condition
    accessor: Callable[[SearchItem], Any]

class RuleEngine:
    def __init__(self, facts: FactStore, rules: RuleStore, strict: bool = True):
        self.facts, self.rules, self.strict = facts, rules, strict
        self._compiled_version = -1
        self._compiled: dict[str, tuple[CompiledCondition, ...]] = {}
    def _compile(self) -> None:
        if self._compiled_version == self.rules.version: return
        self._compiled = {}
        for rule in self.rules:
            compiled = []
            for condition in rule.conditions:
                parts = condition.field.split(".")
                def accessor(item, parts=parts):
                    value: Any = item
                    for part in parts:
                        value = value.get(part) if isinstance(value, dict) else getattr(value, part, None)
                    return value
                compiled.append(CompiledCondition(condition, accessor))
            self._compiled[rule.name] = tuple(compiled)
        self._compiled_version = self.rules.version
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
    def compiled_condition(self, item: SearchItem, compiled: CompiledCondition) -> bool:
        c = compiled.condition
        if c.operator == "related_to":
            relation = c.value if isinstance(c.value, dict) else {"predicate": c.value}
            return bool(self.facts.find(subject=str(compiled.accessor(item)), **relation))
        # Common operators avoid repeated dot-path traversal.
        actual = compiled.accessor(item)
        if c.operator == "eq": return actual == c.value
        if c.operator == "neq": return actual != c.value
        return self.condition(item, c)
    def evaluate(self, item: SearchItem, goals: list[str] | None = None) -> Evaluation:
        self._compile()
        selected = [r for r in self.rules if not goals or r.name in goals or not r.required]
        matched, rejected, delta, accepted = [], [], 0.0, True
        for rule in selected:
            ok = all(self.compiled_condition(item, c) for c in self._compiled[rule.name])
            (matched if ok else rejected).append(rule.name)
            if ok: delta += rule.score_delta
            elif rule.required and self.strict: accepted = False
        return Evaluation(accepted, max(0.0, min(1.0, 0.5 + delta)), matched, rejected)
