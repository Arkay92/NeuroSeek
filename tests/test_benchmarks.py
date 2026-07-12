from benchmarks.retrieval_quality import run


def test_rules_improve_constraint_compliance_and_do_not_reduce_recall():
    results = run(top_k=3)
    dense = results["dense_only"]
    hybrid = results["dense_plus_rules"]

    assert hybrid.constraint_accuracy > dense.constraint_accuracy
    assert hybrid.recall_at_k >= dense.recall_at_k
    assert hybrid.reciprocal_rank >= dense.reciprocal_rank

