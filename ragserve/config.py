"""Environment-driven configuration.

All settings can be overridden with ``RAGSERVE_*`` environment variables.
See ``docs/configuration.md`` for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the pipeline and API."""

    db_path: str = "ragserve.db"
    embedder: str = "hash"
    answerer: str = "extractive"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4
    hash_dim: int = 512
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            db_path=os.environ.get("RAGSERVE_DB_PATH", cls.db_path),
            embedder=os.environ.get("RAGSERVE_EMBEDDER", cls.embedder),
            answerer=os.environ.get("RAGSERVE_ANSWERER", cls.answerer),
            chunk_size=_env_int("RAGSERVE_CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_env_int("RAGSERVE_CHUNK_OVERLAP", cls.chunk_overlap),
            top_k=_env_int("RAGSERVE_TOP_K", cls.top_k),
            hash_dim=_env_int("RAGSERVE_HASH_DIM", cls.hash_dim),
            openai_api_key=os.environ.get("OPENAI_API_KEY", cls.openai_api_key),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", cls.openai_base_url),
            embedding_model=os.environ.get("RAGSERVE_EMBEDDING_MODEL", cls.embedding_model),
            chat_model=os.environ.get("RAGSERVE_CHAT_MODEL", cls.chat_model),
        )
