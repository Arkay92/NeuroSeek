from neuroseek import Condition, NeuroSeekConfig, NeuroSymbolicIndex, Rule


def test_add_many_reports_deduplication_and_replacement():
    index = NeuroSymbolicIndex(dimensions=32)
    report = index.add_many([
        {"id": "a", "text": "first"}, {"id": "a", "text": "replacement"},
        {"id": "b", "text": "second"},
    ], batch_size=2)
    assert (report.added, report.skipped) == (2, 1)
    assert index.records["a"].text == "replacement"
    assert index.add_many([{"id": "a", "text": "new"}]).replaced == 1


def test_query_constraints_and_metadata_postings_reject_collisions():
    index = NeuroSymbolicIndex(dimensions=64)
    index.add_many([
        {"id": "uk", "text": "Parental leave lasts fifty-two weeks.", "metadata": {"region": "uk", "is_current": True, "document_type": "policy"}},
        {"id": "us", "text": "Parental leave lasts twelve weeks.", "metadata": {"region": "us", "is_current": True, "document_type": "policy"}},
        {"id": "old", "text": "Parental leave lasts twenty weeks.", "metadata": {"region": "uk", "is_current": False, "document_type": "policy"}},
    ])
    results = index.search("Show the current UK parental leave policy")
    assert [result.id for result in results] == ["uk"]
    assert "region='uk'" in results[0].explanation.applied_constraints


def test_exact_identifier_is_part_of_sparse_context():
    index = NeuroSymbolicIndex(dimensions=32)
    index.add_many([
        {"id": "target", "text": "Holiday entitlement.", "metadata": {"policy_id": "POL-UK-1042"}},
        {"id": "other", "text": "Holiday entitlement.", "metadata": {"policy_id": "POL-US-1042"}},
    ])
    assert index.search("POL-UK-1042", use_rules=False)[0].id == "target"


def test_cache_versions_follow_rule_and_index_mutations():
    index = NeuroSymbolicIndex(config=NeuroSeekConfig(dimensions=32, query_cache_size=4))
    index.add(id="old", text="policy", metadata={"current": False})
    assert index.search("policy")[0].id == "old"
    index.rules.add(Rule(name="current", conditions=(Condition(field="metadata.current", value=True),), required=True))
    assert index.search("policy") == []
    index.add(id="new", text="policy", metadata={"current": True})
    assert index.search("policy")[0].id == "new"
