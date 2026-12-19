from hybrid_rag.embeddings import HashingEmbedder
from hybrid_rag.retrieval import reciprocal_rank_fusion


def test_hashing_embedder_is_deterministic():
    embedder = HashingEmbedder(dim=64)
    a = embedder.embed(["overdraft fee grace amount"])
    b = embedder.embed(["overdraft fee grace amount"])
    assert a.shape == (1, 64)
    assert (a == b).all()


def test_reciprocal_rank_fusion_prefers_consensus():
    scores = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "a", "d"],
        ],
        k=60,
    )
    assert scores["a"] > scores["c"]
    assert scores["b"] > scores["d"]
    assert scores["b"] > scores["c"]


def test_hybrid_retrieval_finds_overdraft_policy(pipeline):
    hits = pipeline.retrieve("standard overdraft fee grace amount")
    assert hits
    doc_ids = [hit.chunk.doc_id for hit in hits]
    assert "POL-OD-001" in doc_ids


def test_metadata_filter_limits_to_products(pipeline):
    hits = pipeline.retrieve(
        "monthly maintenance fee waived with average daily balance",
        filters={"category": "product"},
    )
    assert hits
    assert all(hit.chunk.metadata["category"] == "product" for hit in hits)
    assert any(hit.chunk.doc_id == "PRD-BC-001" for hit in hits)
