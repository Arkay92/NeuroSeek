from neuroseek import Condition, NeuroSymbolicIndex, Rule

def test_search_filter_explanation_and_rule():
    index=NeuroSymbolicIndex(dimensions=64)
    index.add(id="old", text="notice is two weeks", metadata={"current":False,"trust":.2})
    index.add(id="new", text="notice is four weeks", metadata={"current":True,"trust":1.0})
    index.rules.add(Rule(name="current",conditions=(Condition(field="metadata.current",value=True),),required=True,score_delta=.2))
    results=index.search("four weeks notice",goals=["current"])
    assert [x.id for x in results] == ["new"]
    assert results[0].explanation and "current" in results[0].explanation.matched_rules

def test_persistence(tmp_path):
    index=NeuroSymbolicIndex(dimensions=32); index.add(id="a",text="alpha beta",metadata={"kind":"x"})
    index.facts.add("a","status","active"); index.save(tmp_path)
    loaded=NeuroSymbolicIndex.load(tmp_path)
    assert loaded.search("alpha",filters={"kind":"x"})[0].id == "a"
    assert loaded.facts.find("a","status")[0].object == "active"

def test_remove_and_batch():
    index=NeuroSymbolicIndex(dimensions=16)
    index.add_many([{"id":"a","text":"one"},{"id":"b","text":"two"}]); index.remove("a")
    assert index.deleted_ids == {"a"}
    assert all(result.id != "a" for result in index.search("one", use_rules=False))
    index.compact()
    assert set(index.records) == {"b"}
