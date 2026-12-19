from hybrid_rag.evaluate import evaluate_pipeline


def test_golden_evaluation_metrics_are_computed(pipeline):
    metrics = evaluate_pipeline(pipeline)
    assert metrics["n_in_scope"] >= 10
    assert metrics["n_out_of_scope"] >= 3
    assert 0.0 <= metrics["retrieval_recall_at_k"] <= 1.0
    assert 0.0 <= metrics["citation_accuracy"] <= 1.0
    assert 0.0 <= metrics["mean_faithfulness"] <= 1.0
    assert metrics["retrieval_recall_at_k"] >= 0.75
    assert metrics["citation_accuracy"] >= 0.7
    assert metrics["refusal_accuracy"] >= 0.75
