from __future__ import annotations

import pytest

from tests.conftest import COFFEE_DOC


def test_ingest_reports_chunk_count(pipeline):
    result = pipeline.ingest_text(COFFEE_DOC, source="coffee.md")
    assert result.source == "coffee.md"
    assert result.chunks >= 1
    assert pipeline.store.stats()["documents"] == 1


def test_ingest_empty_document_raises(pipeline):
    with pytest.raises(ValueError):
        pipeline.ingest_text("   ", source="blank.md")


def test_query_empty_question_raises(pipeline):
    with pytest.raises(ValueError):
        pipeline.query("   ")


def test_query_retrieves_the_relevant_document(populated_pipeline):
    answer = populated_pipeline.query("What water temperature for pour over coffee?", k=2)
    assert answer.chunks
    assert answer.chunks[0].source == "coffee.md"
    assert "92" in answer.text


def test_query_scores_are_descending(populated_pipeline):
    answer = populated_pipeline.query("telescope planets night sky", k=4)
    scores = [chunk.score for chunk in answer.chunks]
    assert scores == sorted(scores, reverse=True)
    assert answer.chunks[0].source == "astronomy.md"


def test_query_with_empty_index_returns_fallback(pipeline):
    answer = pipeline.query("anything at all")
    assert answer.chunks == []
    assert "No relevant passages" in answer.text


def test_ingest_file_uses_filename_as_source(pipeline, tmp_path):
    file_path = tmp_path / "guide.md"
    file_path.write_text(COFFEE_DOC, encoding="utf-8")
    result = pipeline.ingest_file(file_path)
    assert result.source == "guide.md"
