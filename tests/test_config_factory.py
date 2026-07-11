from __future__ import annotations

import pytest

from ragserve.config import Settings
from ragserve.embeddings import HashEmbedder, OpenAIEmbedder
from ragserve.factory import build_answerer, build_embedder, build_pipeline
from ragserve.llm import ExtractiveAnswerer, OpenAIAnswerer
from ragserve.pipeline import RagPipeline


def test_settings_defaults():
    settings = Settings()
    assert settings.embedder == "hash"
    assert settings.answerer == "extractive"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 150


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("RAGSERVE_DB_PATH", "/tmp/custom.db")
    monkeypatch.setenv("RAGSERVE_EMBEDDER", "openai")
    monkeypatch.setenv("RAGSERVE_CHUNK_SIZE", "1000")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    settings = Settings.from_env()
    assert settings.db_path == "/tmp/custom.db"
    assert settings.embedder == "openai"
    assert settings.chunk_size == 1000
    assert settings.openai_api_key == "test-key"


def test_settings_rejects_non_integer_env(monkeypatch):
    monkeypatch.setenv("RAGSERVE_CHUNK_SIZE", "not-a-number")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_build_embedder_hash():
    embedder = build_embedder(Settings(hash_dim=128))
    assert isinstance(embedder, HashEmbedder)
    assert embedder.dim == 128


def test_build_embedder_openai():
    settings = Settings(embedder="openai", openai_api_key="test-key")
    embedder = build_embedder(settings)
    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.model == settings.embedding_model


def test_build_embedder_unknown():
    with pytest.raises(ValueError):
        build_embedder(Settings(embedder="bogus"))


def test_build_answerer_extractive():
    assert isinstance(build_answerer(Settings()), ExtractiveAnswerer)


def test_build_answerer_openai():
    settings = Settings(answerer="openai", openai_api_key="test-key")
    answerer = build_answerer(settings)
    assert isinstance(answerer, OpenAIAnswerer)
    assert answerer.model == settings.chat_model


def test_build_answerer_unknown():
    with pytest.raises(ValueError):
        build_answerer(Settings(answerer="bogus"))


def test_build_pipeline_applies_settings():
    pipeline = build_pipeline(Settings(db_path=":memory:", chunk_size=500, chunk_overlap=50))
    assert isinstance(pipeline, RagPipeline)
    assert pipeline.chunk_size == 500
    assert pipeline.chunk_overlap == 50


def test_build_pipeline_reads_environment(monkeypatch):
    monkeypatch.setenv("RAGSERVE_DB_PATH", ":memory:")
    monkeypatch.setenv("RAGSERVE_CHUNK_SIZE", "600")
    pipeline = build_pipeline()
    assert isinstance(pipeline, RagPipeline)
    assert pipeline.chunk_size == 600
