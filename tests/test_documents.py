from pathlib import Path

from hybrid_rag.documents import chunk_documents, load_documents

ROOT = Path(__file__).resolve().parents[1]


def test_loads_synthetic_banking_documents():
    docs = load_documents(ROOT / "data" / "documents")
    assert len(docs) >= 12
    ids = {doc.doc_id for doc in docs}
    assert "POL-OD-001" in ids
    assert "PRD-HY-001" in ids
    assert all(doc.category in {"policy", "product"} for doc in docs)


def test_chunking_preserves_metadata():
    docs = load_documents(ROOT / "data" / "documents")
    chunks = chunk_documents(docs, chunk_size=420, chunk_overlap=80)
    assert len(chunks) >= len(docs)
    sample = chunks[0]
    assert sample.chunk_id.startswith(sample.doc_id)
    assert sample.metadata["category"] in {"policy", "product"}
    assert sample.text
