from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")

from ragserve.embeddings import OpenAIEmbedder  # noqa: E402
from ragserve.llm import OpenAIAnswerer  # noqa: E402
from ragserve.pipeline import RetrievedChunk  # noqa: E402


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _chunk(text="Use water between 92 and 96 degrees.", source="coffee.md"):
    return RetrievedChunk(
        document_id="doc1",
        source=source,
        chunk_index=0,
        text=text,
        score=0.9,
    )


def test_openai_embedder_requires_api_key():
    with pytest.raises(ValueError):
        OpenAIEmbedder(api_key="")


def test_openai_embedder_orders_vectors_by_index(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return FakeResponse(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            }
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    embedder = OpenAIEmbedder(api_key="test-key")
    vectors = embedder.embed_many(["first", "second"])
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert captured["url"].endswith("/embeddings")
    assert captured["json"]["input"] == ["first", "second"]
    assert captured["headers"]["Authorization"] == "Bearer test-key"


def test_openai_embedder_embed_returns_first_vector(monkeypatch):
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeResponse({"data": [{"index": 0, "embedding": [0.5, 0.5]}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert OpenAIEmbedder(api_key="test-key").embed("hello") == [0.5, 0.5]


def test_openai_answerer_requires_api_key():
    with pytest.raises(ValueError):
        OpenAIAnswerer(api_key="")


def test_openai_answerer_falls_back_without_chunks():
    answerer = OpenAIAnswerer(api_key="test-key")
    assert "No relevant passages" in answerer.answer("anything", [])


def test_openai_answerer_sends_context_and_parses_reply(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return FakeResponse(
            {"choices": [{"message": {"content": "  Between 92 and 96 degrees.  "}}]}
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    answerer = OpenAIAnswerer(api_key="test-key", model="test-model")
    reply = answerer.answer("What temperature?", [_chunk()])
    assert reply == "Between 92 and 96 degrees."
    assert captured["url"].endswith("/chat/completions")
    assert captured["json"]["model"] == "test-model"
    user_message = captured["json"]["messages"][1]["content"]
    assert "[1] (source: coffee.md)" in user_message
    assert "What temperature?" in user_message
