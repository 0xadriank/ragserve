from __future__ import annotations

import pytest

from ragserve.embeddings import HashEmbedder
from ragserve.store import VectorStore


@pytest.fixture()
def store() -> VectorStore:
    return VectorStore(":memory:")


@pytest.fixture()
def embedder() -> HashEmbedder:
    return HashEmbedder(dim=256)


def test_add_and_search_returns_best_match(store, embedder):
    texts = [
        "Espresso is brewed under nine bars of pressure.",
        "Saturn has a spectacular ring system.",
    ]
    store.add_document("notes.md", texts, embedder.embed_many(texts))

    hits = store.search(embedder.embed("how much pressure for espresso"), k=1)
    assert len(hits) == 1
    assert "pressure" in hits[0].text
    assert hits[0].source == "notes.md"


def test_search_respects_k(store, embedder):
    texts = [f"document number {i}" for i in range(5)]
    store.add_document("many.md", texts, embedder.embed_many(texts))
    assert len(store.search(embedder.embed("document"), k=3)) == 3


def test_search_rejects_bad_k(store, embedder):
    with pytest.raises(ValueError):
        store.search(embedder.embed("anything"), k=0)


def test_scores_are_sorted_descending(store, embedder):
    texts = ["coffee brewing guide", "star charts", "coffee grinder settings"]
    store.add_document("mixed.md", texts, embedder.embed_many(texts))
    hits = store.search(embedder.embed("coffee"), k=3)
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_stats_counts_documents_and_chunks(store, embedder):
    assert store.stats() == {"documents": 0, "chunks": 0}
    texts = ["one", "two", "three"]
    store.add_document("a.md", texts, embedder.embed_many(texts))
    store.add_document("b.md", texts[:1], embedder.embed_many(texts[:1]))
    assert store.stats() == {"documents": 2, "chunks": 4}


def test_delete_document_removes_chunks(store, embedder):
    texts = ["to be deleted"]
    document_id = store.add_document("gone.md", texts, embedder.embed_many(texts))
    assert store.delete_document(document_id) is True
    assert store.stats() == {"documents": 0, "chunks": 0}
    assert store.delete_document(document_id) is False


def test_mismatched_lengths_raise(store, embedder):
    with pytest.raises(ValueError):
        store.add_document("bad.md", ["one", "two"], [embedder.embed("one")])


def test_empty_document_raises(store):
    with pytest.raises(ValueError):
        store.add_document("empty.md", [], [])


def test_persistence_roundtrip(tmp_path, embedder):
    db_path = str(tmp_path / "index.db")
    first = VectorStore(db_path)
    texts = ["persisted across connections"]
    first.add_document("disk.md", texts, embedder.embed_many(texts))
    first.close()

    second = VectorStore(db_path)
    hits = second.search(embedder.embed("persisted"), k=1)
    assert hits and hits[0].text == "persisted across connections"
    second.close()
