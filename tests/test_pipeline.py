def test_in_scope_answer_includes_citation_and_fee(pipeline):
    result = pipeline.query("What is the standard overdraft fee?")
    assert result.refused is False
    assert "$35" in result.answer
    assert result.citations
    assert any(cite["doc_id"] == "POL-OD-001" for cite in result.citations)
    assert result.faithfulness >= 0.7


def test_out_of_scope_query_is_refused(pipeline):
    result = pipeline.query("How do I bake sourdough bread at home?")
    assert result.refused is True
    assert "cannot answer" in result.answer.lower()
    assert result.citations == []


def test_query_is_logged(pipeline, settings):
    pipeline.query("What is the outgoing international wire fee?")
    log_path = settings.log_dir / "queries.jsonl"
    assert log_path.exists()
    contents = log_path.read_text(encoding="utf-8")
    assert "rag_query" in contents
    assert "retrieved" in contents
    assert "POL-WT-001" in contents or "international wire" in contents.lower()
