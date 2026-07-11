from __future__ import annotations

import math

import pytest

from ragserve.embeddings import HashEmbedder


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_embedding_has_configured_dimension():
    embedder = HashEmbedder(dim=128)
    assert len(embedder.embed("hello world")) == 128


def test_embeddings_are_deterministic():
    embedder = HashEmbedder()
    assert embedder.embed("the same text") == embedder.embed("the same text")


def test_embeddings_are_normalized():
    embedder = HashEmbedder()
    vector = embedder.embed("normalize me please")
    norm = math.sqrt(sum(v * v for v in vector))
    assert norm == pytest.approx(1.0)


def test_empty_text_produces_zero_vector():
    embedder = HashEmbedder(dim=64)
    assert embedder.embed("") == [0.0] * 64


def test_similar_texts_score_higher_than_unrelated_ones():
    embedder = HashEmbedder()
    query = embedder.embed("how hot should the water be for brewing coffee")
    related = embedder.embed("use water between 92 and 96 degrees to brew coffee")
    unrelated = embedder.embed("the stock market closed higher on Friday")
    assert _dot(query, related) > _dot(query, unrelated)


def test_embed_many_matches_embed():
    embedder = HashEmbedder()
    texts = ["first text", "second text"]
    assert embedder.embed_many(texts) == [embedder.embed(t) for t in texts]


def test_invalid_dimension_raises():
    with pytest.raises(ValueError):
        HashEmbedder(dim=0)
