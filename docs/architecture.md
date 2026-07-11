# Architecture

## Overview

```
            ingest                          query
  text ──► chunking ──► embeddings ──► SQLite store
                                           │
  question ──► embeddings ──► cosine search ┘──► answerer ──► answer + sources
```

The pipeline (`ragserve.pipeline.RagPipeline`) wires four small components
together. Each component hides behind a minimal interface, so backends can
be swapped without touching the rest of the code.

## Components

### Chunking (`ragserve.chunking`)

Documents are split into overlapping chunks of at most `chunk_size`
characters. The splitter prefers paragraph boundaries and falls back to
word-boundary splits for very long paragraphs. Consecutive chunks share an
overlapping tail so answers that span a boundary are still retrievable.

### Embeddings (`ragserve.embeddings`)

Two interchangeable backends implement the `Embedder` protocol:

- **HashEmbedder** (default): signed feature hashing over word unigrams and
  bigrams with a stopword filter. Deterministic, dependency-free, and fast.
  Vectors are L2-normalized so dot product equals cosine similarity.
- **OpenAIEmbedder**: calls an OpenAI-compatible `/embeddings` endpoint.

### Store (`ragserve.store`)

An SQLite database with two tables (`documents`, `chunks`). Embeddings are
stored as JSON arrays. Search is a brute-force cosine scan, which is simple,
portable, and fast enough for the corpus sizes this project targets
(thousands of chunks). A single connection guarded by a lock makes the store
safe to share across API worker threads; `ON DELETE CASCADE` keeps chunks
consistent with their documents.

### Answering (`ragserve.llm`)

Two interchangeable backends implement the `Answerer` protocol:

- **ExtractiveAnswerer** (default): returns the highest-scoring passages
  verbatim, tagged with their sources. No network, no dependencies.
- **OpenAIAnswerer**: sends the retrieved context and the question to a chat
  completion endpoint with a grounding system prompt.

## Entry points

- **CLI** (`ragserve.cli`): `ingest`, `query`, `stats`, `serve`.
- **HTTP API** (`ragserve.api`): a FastAPI app built by `create_app()`. The
  factory pattern keeps imports side-effect free and lets tests inject an
  in-memory pipeline.
- **Factory** (`ragserve.factory`): builds a pipeline from `Settings`, which
  reads `RAGSERVE_*` environment variables.

## Design choices

- **Zero-dependency core.** The default configuration runs anywhere Python
  runs — no API keys, no model downloads, no vector database. This keeps
  tests hermetic and deployments trivial.
- **Brute-force search over ANN indexes.** For small corpora the constant
  factors dominate; SQLite plus a linear scan is simpler and has no
  background index maintenance.
- **Protocols over inheritance.** Backends implement structural interfaces
  (`Embedder`, `Answerer`), so new providers only need to match the method
  signatures.
