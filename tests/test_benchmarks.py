from benchmarks.retrieval_quality import run


def test_rules_improve_constraint_compliance_and_do_not_reduce_recall():
    results = run()
    dense = results["dense_only"]
    hybrid = results["hybrid_plus_rules"]

    assert hybrid.constraint_accuracy > dense.constraint_accuracy
    assert hybrid.recall_at_3 >= dense.recall_at_3
    assert hybrid.reciprocal_rank >= dense.reciprocal_rank
    assert hybrid.forbidden_result_rate < dense.forbidden_result_rate
    assert hybrid.explanation_fidelity == 1.0
