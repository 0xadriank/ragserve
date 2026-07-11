from __future__ import annotations

import pytest

from ragserve.embeddings import HashEmbedder
from ragserve.llm import ExtractiveAnswerer
from ragserve.pipeline import RagPipeline
from ragserve.store import VectorStore

COFFEE_DOC = """Pour over brewing rewards precision.

Use water between 92 and 96 degrees Celsius for pour over coffee.
Hotter water extracts faster and can make the cup bitter, while cooler
water leaves the coffee sour and underdeveloped.

A medium-fine grind works best. Aim for a total brew time of about
three minutes for a single cup.
"""

ASTRONOMY_DOC = """The night sky changes with the seasons.

Orion dominates winter evenings in the northern hemisphere, while
Scorpius rules the summer. A small telescope reveals the moons of
Jupiter and the rings of Saturn.

Light pollution is the biggest obstacle for city stargazers.
"""


@pytest.fixture()
def pipeline() -> RagPipeline:
    return RagPipeline(
        store=VectorStore(":memory:"),
        embedder=HashEmbedder(dim=512),
        answerer=ExtractiveAnswerer(),
        chunk_size=400,
        chunk_overlap=80,
    )


@pytest.fixture()
def populated_pipeline(pipeline: RagPipeline) -> RagPipeline:
    pipeline.ingest_text(COFFEE_DOC, source="coffee.md")
    pipeline.ingest_text(ASTRONOMY_DOC, source="astronomy.md")
    return pipeline
