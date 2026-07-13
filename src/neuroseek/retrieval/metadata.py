from __future__ import annotations
from collections import defaultdict
from typing import Any


class MetadataPostings:
    def __init__(self):
        self._postings: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._values: dict[str, dict[str, Any]] = defaultdict(dict)

    @staticmethod
    def _key(value: Any) -> str:
        return repr(value)

    def add_many(self, records) -> None:
        for item in records:
            self.remove([item.id])
            for field, value in item.metadata.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    self._postings[field][self._key(value)].add(item.id)
                    self._values[item.id][field] = value

    def remove(self, ids: list[str]) -> None:
        for id_ in ids:
            for field, value in self._values.pop(id_, {}).items():
                self._postings[field][self._key(value)].discard(id_)

    def allowed(self, filters: dict[str, Any], universe: set[str]) -> set[str]:
        allowed = universe.copy()
        for field, value in filters.items():
            if isinstance(value, (list, tuple, set)):
                matches = set().union(*(self._postings[field].get(self._key(x), set()) for x in value))
            else:
                matches = self._postings[field].get(self._key(value), set())
            allowed &= matches
        return allowed

    def contains(self, field: str, value: Any) -> bool:
        """Return whether a value is represented, avoiding speculative empty filters."""
        return bool(self._postings[field].get(self._key(value)))
