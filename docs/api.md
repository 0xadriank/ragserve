# API reference

Start the server:

```bash
ragserve serve --port 8000
# or
uvicorn ragserve.api:create_app --factory
```

Interactive OpenAPI docs: `http://localhost:8000/docs`.

## GET /health

Liveness probe.

```json
{ "status": "ok", "version": "0.1.0" }
```

## GET /stats

Index statistics.

```json
{ "documents": 3, "chunks": 12 }
```

## POST /documents

Index a document. Returns `201 Created`.

Request body:

| Field    | Type   | Required | Notes                          |
| -------- | ------ | -------- | ------------------------------ |
| `text`   | string | yes      | Raw document text (non-empty). |
| `source` | string | no       | Label, default `"inline"`.     |

```bash
curl -X POST http://localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{"text": "Use water between 92 and 96 degrees Celsius.", "source": "brewing.md"}'
```

Response:

```json
{ "document_id": "8c6e...", "source": "brewing.md", "chunks": 1 }
```

## POST /query

Ask a question over the indexed documents.

Request body:

| Field      | Type   | Required | Notes                       |
| ---------- | ------ | -------- | --------------------------- |
| `question` | string | yes      | Non-empty.                  |
| `top_k`    | int    | no       | 1–20, default 4.            |

```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "What water temperature should I use?", "top_k": 2}'
```

Response:

```json
{
  "answer": "[brewing.md] Use water between 92 and 96 degrees Celsius.",
  "sources": [
    {
      "source": "brewing.md",
      "chunk_index": 0,
      "score": 0.4321,
      "snippet": "Use water between 92 and 96 degrees Celsius."
    }
  ]
}
```

## Errors

Validation failures return `422 Unprocessable Entity` with FastAPI's
standard error body.
