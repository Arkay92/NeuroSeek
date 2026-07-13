from __future__ import annotations
from collections.abc import Iterable
from neuroseek.models import Fact, Rule

class FactStore:
    def __init__(self, facts: Iterable[Fact] = ()): self._facts = list(facts); self.version = 0
    def add(self, subject: str | Fact, predicate: str | None = None, object=None, **kwargs) -> Fact:
        fact = subject if isinstance(subject, Fact) else Fact(subject=subject, predicate=predicate, object=object, **kwargs)
        if fact not in self._facts: self._facts.append(fact); self.version += 1
        return fact
    def remove(self, subject: str, predicate: str | None = None):
        self._facts = [f for f in self._facts if not (f.subject == subject and (predicate is None or f.predicate == predicate))]
        self.version += 1
    def find(self, subject=None, predicate=None, object=None):
        return [f for f in self._facts if (subject is None or f.subject == subject) and (predicate is None or f.predicate == predicate) and (object is None or f.object == object)]
    def __iter__(self): return iter(self._facts)

class RuleStore:
    def __init__(self, rules: Iterable[Rule] = ()): self._rules = list(rules); self.version = 0
    def add(self, rule: Rule): self._rules = [r for r in self._rules if r.name != rule.name] + [rule]; self.version += 1; return rule
    def remove(self, name: str): self._rules = [r for r in self._rules if r.name != name]; self.version += 1
    def get(self, name: str): return next((r for r in self._rules if r.name == name), None)
    def __iter__(self): return iter(self._rules)

class KnowledgeBase:
    def __init__(self): self.facts, self.rules = FactStore(), RuleStore()
