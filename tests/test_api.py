from fastapi.testclient import TestClient

from hybrid_rag import api as api_module


def test_health_and_query_endpoints(pipeline, monkeypatch):
    monkeypatch.setattr(api_module, "pipeline", pipeline)
    client = TestClient(api_module.app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 12

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Hybrid RAG" in ui.text

    response = client.post("/query", json={"query": "What is the current APY for High-Yield Savings?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["refused"] is False
    assert "4.25" in payload["answer"]
    assert payload["citations"]

    examples = client.get("/examples")
    assert examples.status_code == 200
    items = examples.json()["items"]
    assert len(items) >= 16
    assert items[0]["query"]
