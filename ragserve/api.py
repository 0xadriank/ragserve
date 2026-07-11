"""HTTP API.

Run locally with::

    uvicorn ragserve.api:create_app --factory --reload

The factory pattern keeps module import free of side effects, which makes
the app easy to test with an injected pipeline.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .factory import build_pipeline
from .pipeline import RagPipeline

_SNIPPET_LENGTH = 200


class IngestRequest(BaseModel):
    text: str = Field(min_length=1, description="Raw document text to index.")
    source: str = Field(default="inline", max_length=255, description="Label for the document.")


class IngestResponse(BaseModel):
    document_id: str
    source: str
    chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, description="Natural-language question.")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of chunks to retrieve.")


class SourceOut(BaseModel):
    source: str
    chunk_index: int
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceOut]


class StatsResponse(BaseModel):
    documents: int
    chunks: int


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    """Create the FastAPI app, optionally with an injected pipeline."""
    app = FastAPI(
        title="ragserve",
        version=__version__,
        description="A small, self-contained retrieval-augmented generation service.",
    )
    app.state.pipeline = pipeline or build_pipeline(Settings.from_env())

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/stats", response_model=StatsResponse)
    def stats() -> StatsResponse:
        return StatsResponse(**app.state.pipeline.store.stats())

    @app.post("/documents", response_model=IngestResponse, status_code=201)
    def ingest(request: IngestRequest) -> IngestResponse:
        result = app.state.pipeline.ingest_text(request.text, source=request.source)
        return IngestResponse(
            document_id=result.document_id,
            source=result.source,
            chunks=result.chunks,
        )

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        answer = app.state.pipeline.query(request.question, k=request.top_k)
        return QueryResponse(
            answer=answer.text,
            sources=[
                SourceOut(
                    source=chunk.source,
                    chunk_index=chunk.chunk_index,
                    score=round(chunk.score, 4),
                    snippet=chunk.text[:_SNIPPET_LENGTH],
                )
                for chunk in answer.chunks
            ],
        )

    return app
