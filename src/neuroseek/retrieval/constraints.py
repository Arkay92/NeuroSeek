from __future__ import annotations
import re
from neuroseek.models import QueryConstraint

REGIONS = {"uk": "uk", "united kingdom": "uk", "us": "us", "usa": "us", "united states": "us"}
STATUSES = {"current": True, "latest": True, "archived": False, "expired": False, "draft": "draft"}


def extract_constraints(query: str) -> list[QueryConstraint]:
    lowered = query.casefold()
    output: list[QueryConstraint] = []
    for alias, value in sorted(REGIONS.items(), key=lambda x: -len(x[0])):
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            output.append(QueryConstraint(field="region", value=value, confidence=0.99, mode="hard")); break
    for alias, value in STATUSES.items():
        if re.search(rf"\b{alias}\b", lowered):
            output.append(QueryConstraint(field="is_current", value=value, confidence=0.95, mode="hard")); break
    if re.search(r"\b(policy|policies)\b", lowered):
        output.append(QueryConstraint(field="document_type", value="policy", confidence=0.9, mode="hard"))
    return output

