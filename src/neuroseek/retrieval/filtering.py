from neuroseek.models import Condition, SearchItem
from neuroseek.symbolic.rule_engine import RuleEngine

def matches_filters(item: SearchItem, filters: dict | None, engine: RuleEngine) -> bool:
    if not filters: return True
    return all(engine.condition(item, Condition(field=f"metadata.{key}", operator="in" if isinstance(value, (list, tuple, set)) else "eq", value=value)) for key, value in filters.items())

