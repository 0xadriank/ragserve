# ragserve

A small, self-contained retrieval-augmented generation (RAG) service.

Drop in your text files, then ask questions over them through a CLI or a
JSON API. The core has **zero third-party dependencies**: chunking,
embeddings, and vector search all run on the standard library and SQLite.
When you want real LLM answers, flip two environment variables and it
talks to OpenAI (or any compatible endpoint) instead.

## Why this exists

Most RAG stacks pull in a vector database, an orchestration framework,
and a dozen transitive dependencies before you can ask a single question.
For small and medium corpora (say, up to a few tens of thousands of
chunks) none of that is necessary. A brute-force cosine scan over SQLite
is simple, portable, easy to debug, and fast enough.

## Features

- **Ingestion**: paragraph-aware chunking with configurable size and overlap
- **Embeddings**: deterministic feature-hashing embedder (offline, no deps),
  or OpenAI embeddings via one env var
- **Storage**: SQLite vector store, a single file you can back up with `cp`
- **Answers**: extractive mode (returns the best passages verbatim with
  sources) or generated answers through a chat-completion endpoint
- **Interfaces**: a `ragserve` CLI and a FastAPI JSON API
- **Ops**: Dockerfile, docker-compose, GitHub Actions CI (lint, tests on
  three Python versions, Docker build + smoke test)

## Quickstart

```bash
pip install -e ".[api]"

# Index the bundled example docs
ragserve ingest examples/docs

# Ask a question
ragserve query "What water temperature should I use for pour over?" --show-sources

# Run the API
ragserve serve --port 8000
```

Then from another terminal:

```bash
curl -X POST http://localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{"text": "The support rota changes every Monday.", "source": "handbook.md"}'

curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "When does the support rota change?"}'
```

## Docker

```bash
docker compose up --build
```

The index lives in a named volume (`ragserve-data`), so it survives
restarts. See `docker-compose.yml` for the OpenAI switches.

## Using real LLM answers

The default configuration is fully offline. To use OpenAI (or any
API-compatible service) for embeddings and answer generation:

```bash
export RAGSERVE_EMBEDDER=openai
export RAGSERVE_ANSWERER=openai
export OPENAI_API_KEY=sk-...
```

Note: hash embeddings and OpenAI embeddings are not comparable, so
re-ingest your documents after switching embedders.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `RAGSERVE_DB_PATH` | `ragserve.db` | SQLite index location |
| `RAGSERVE_EMBEDDER` | `hash` | `hash` or `openai` |
| `RAGSERVE_ANSWERER` | `extractive` | `extractive` or `openai` |
| `RAGSERVE_CHUNK_SIZE` | `800` | Max chunk size in characters |
| `RAGSERVE_CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `RAGSERVE_TOP_K` | `4` | Chunks retrieved per query |
| `OPENAI_API_KEY` | – | Required for the `openai` backends |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Any compatible endpoint |

The full reference is in [docs/configuration.md](docs/configuration.md).

## Development

```bash
pip install -e ".[dev]"
make lint
make test
```

Tests run entirely offline; the API tests are skipped automatically if
FastAPI is not installed.

## Docs

- [Architecture](docs/architecture.md) – components, data flow, design notes
- [API reference](docs/api.md) – endpoints with request/response examples
- [Configuration](docs/configuration.md) – all environment variables

## License

MIT
