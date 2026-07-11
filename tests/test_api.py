from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from ragserve.api import create_app  # noqa: E402
from tests.conftest import ASTRONOMY_DOC, COFFEE_DOC  # noqa: E402


@pytest.fixture()
def client(pipeline):
    app = create_app(pipeline)
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_and_stats(client):
    response = client.post("/documents", json={"text": COFFEE_DOC, "source": "coffee.md"})
    assert response.status_code == 201
    body = response.json()
    assert body["source"] == "coffee.md"
    assert body["chunks"] >= 1
    assert body["document_id"]

    stats = client.get("/stats").json()
    assert stats["documents"] == 1
    assert stats["chunks"] == body["chunks"]


def test_query_returns_answer_with_sources(client):
    client.post("/documents", json={"text": COFFEE_DOC, "source": "coffee.md"})
    client.post("/documents", json={"text": ASTRONOMY_DOC, "source": "astronomy.md"})

    response = client.post(
        "/query",
        json={"question": "What water temperature for pour over?", "top_k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert "92" in body["answer"]
    assert body["sources"]
    assert body["sources"][0]["source"] == "coffee.md"
    assert 0.0 <= body["sources"][0]["score"] <= 1.0


def test_ingest_validation_rejects_empty_text(client):
    response = client.post("/documents", json={"text": ""})
    assert response.status_code == 422


def test_query_validation_rejects_bad_top_k(client):
    response = client.post("/query", json={"question": "hi", "top_k": 0})
    assert response.status_code == 422
