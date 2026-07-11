"""Builds pipeline components from settings."""

from __future__ import annotations

from .config import Settings
from .embeddings import Embedder, HashEmbedder, OpenAIEmbedder
from .llm import Answerer, ExtractiveAnswerer, OpenAIAnswerer
from .pipeline import RagPipeline
from .store import VectorStore


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hash":
        return HashEmbedder(dim=settings.hash_dim)
    if settings.embedder == "openai":
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            base_url=settings.openai_base_url,
        )
    raise ValueError(f"unknown embedder: {settings.embedder!r} (expected 'hash' or 'openai')")


def build_answerer(settings: Settings) -> Answerer:
    if settings.answerer == "extractive":
        return ExtractiveAnswerer()
    if settings.answerer == "openai":
        return OpenAIAnswerer(
            api_key=settings.openai_api_key,
            model=settings.chat_model,
            base_url=settings.openai_base_url,
        )
    raise ValueError(
        f"unknown answerer: {settings.answerer!r} (expected 'extractive' or 'openai')"
    )


def build_pipeline(settings: Settings | None = None) -> RagPipeline:
    """Build a ready-to-use pipeline from settings (or the environment)."""
    settings = settings or Settings.from_env()
    return RagPipeline(
        store=VectorStore(settings.db_path),
        embedder=build_embedder(settings),
        answerer=build_answerer(settings),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
