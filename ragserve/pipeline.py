"""The RAG pipeline: ingestion and querying."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text
from .embeddings import Embedder
from .llm import Answerer
from .store import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by retrieval, with its relevance score."""

    document_id: str
    source: str
    chunk_index: int
    text: str
    score: float


@dataclass(frozen=True)
class Answer:
    """The result of a query: generated text plus supporting chunks."""

    question: str
    text: str
    chunks: list[RetrievedChunk]


@dataclass(frozen=True)
class IngestResult:
    """The result of ingesting one document."""

    document_id: str
    source: str
    chunks: int


class RagPipeline:
    """Wires together chunking, embeddings, storage, and answering."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        answerer: Answerer,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.answerer = answerer
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_text(self, text: str, source: str = "inline") -> IngestResult:
        """Chunk, embed, and store a piece of text."""
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        if not chunks:
            raise ValueError("document is empty after chunking")
        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed_many(texts)
        document_id = self.store.add_document(source, texts, embeddings)
        return IngestResult(document_id=document_id, source=source, chunks=len(chunks))

    def ingest_file(self, path: str | Path) -> IngestResult:
        """Read a UTF-8 text file and ingest it, using the filename as source."""
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        return self.ingest_text(text, source=file_path.name)

    def query(self, question: str, k: int = 4) -> Answer:
        """Retrieve the most relevant chunks and produce an answer."""
        if not question.strip():
            raise ValueError("question must not be empty")
        embedding = self.embedder.embed(question)
        hits = self.store.search(embedding, k=k)
        retrieved = [
            RetrievedChunk(
                document_id=hit.document_id,
                source=hit.source,
                chunk_index=hit.chunk_index,
                text=hit.text,
                score=hit.score,
            )
            for hit in hits
        ]
        text = self.answerer.answer(question, retrieved)
        return Answer(question=question, text=text, chunks=retrieved)
