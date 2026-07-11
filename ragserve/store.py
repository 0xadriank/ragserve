"""SQLite-backed vector store with brute-force cosine search.

For the corpus sizes this project targets (thousands of chunks), a linear
scan over an SQLite table is simple, portable, and fast enough. The store
owns a single connection guarded by a lock, so it is safe to share across
API worker threads.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""


@dataclass(frozen=True)
class SearchHit:
    """A single retrieval result."""

    document_id: str
    source: str
    chunk_index: int
    text: str
    score: float


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


class VectorStore:
    """Persists documents, chunks, and embeddings in SQLite."""

    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def add_document(
        self,
        source: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> str:
        """Store a document and its chunk embeddings. Returns the document id."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            raise ValueError("cannot add a document with no chunks")
        document_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO documents (id, source, created_at) VALUES (?, ?, ?)",
                (document_id, source, created_at),
            )
            self._conn.executemany(
                "INSERT INTO chunks (document_id, chunk_index, text, embedding)"
                " VALUES (?, ?, ?, ?)",
                [
                    (document_id, index, text, json.dumps(list(embedding)))
                    for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                ],
            )
            self._conn.commit()
        return document_id

    def search(self, embedding: Sequence[float], k: int = 4) -> list[SearchHit]:
        """Return the ``k`` chunks most similar to ``embedding``."""
        if k <= 0:
            raise ValueError("k must be positive")
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.document_id, d.source, c.chunk_index, c.text, c.embedding"
                " FROM chunks c JOIN documents d ON d.id = c.document_id"
            ).fetchall()
        hits = [
            SearchHit(
                document_id=document_id,
                source=source,
                chunk_index=chunk_index,
                text=text,
                score=_cosine(embedding, json.loads(stored)),
            )
            for document_id, source, chunk_index, text, stored in rows
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:k]

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and its chunks. Returns True if it existed."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def stats(self) -> dict[str, int]:
        """Return document and chunk counts."""
        with self._lock:
            documents = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": documents, "chunks": chunks}

    def close(self) -> None:
        self._conn.close()
