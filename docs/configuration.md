# Configuration

All settings are read from environment variables by `Settings.from_env()`.
Every variable is optional; defaults work fully offline.

| Variable                   | Default                       | Description                                      |
| -------------------------- | ----------------------------- | ------------------------------------------------ |
| `RAGSERVE_DB_PATH`         | `ragserve.db`                 | SQLite database path (`:memory:` for ephemeral). |
| `RAGSERVE_EMBEDDER`        | `hash`                        | `hash` or `openai`.                              |
| `RAGSERVE_ANSWERER`        | `extractive`                  | `extractive` or `openai`.                        |
| `RAGSERVE_CHUNK_SIZE`      | `800`                         | Max chunk size in characters.                    |
| `RAGSERVE_CHUNK_OVERLAP`   | `150`                         | Overlap between consecutive chunks.              |
| `RAGSERVE_TOP_K`           | `4`                           | Default number of chunks to retrieve.            |
| `RAGSERVE_HASH_DIM`        | `512`                         | Vector dimension for the hash embedder.          |
| `OPENAI_API_KEY`           | (empty)                       | Required for the `openai` backends.              |
| `OPENAI_BASE_URL`          | `https://api.openai.com/v1`   | Any OpenAI-compatible endpoint.                  |
| `RAGSERVE_EMBEDDING_MODEL` | `text-embedding-3-small`      | Embedding model name.                            |
| `RAGSERVE_CHAT_MODEL`      | `gpt-4o-mini`                 | Chat model name.                                 |

## Examples

### Fully offline (default)

```bash
ragserve ingest examples/docs
ragserve query "What water temperature should I use?"
```

### OpenAI-backed

```bash
export RAGSERVE_EMBEDDER=openai
export RAGSERVE_ANSWERER=openai
export OPENAI_API_KEY=sk-...
ragserve serve
```

### Docker

Set variables in `docker-compose.yml` or pass them with `-e`:

```bash
docker run --rm -p 8000:8000 \
  -e RAGSERVE_CHUNK_SIZE=600 \
  -v ragserve-data:/data \
  ragserve
```

In the container the database defaults to `/data/ragserve.db`, so mount a
volume at `/data` to persist the index.
