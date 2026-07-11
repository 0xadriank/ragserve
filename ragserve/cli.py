"""Command-line interface.

Examples::

    ragserve ingest examples/docs
    ragserve query "What water temperature should I use for pour over?"
    ragserve stats
    ragserve serve --port 8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings
from .factory import build_pipeline

_TEXT_SUFFIXES = {".txt", ".md", ".rst"}


def _iter_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(
                child
                for child in sorted(path.rglob("*"))
                if child.is_file() and child.suffix.lower() in _TEXT_SUFFIXES
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"no such file or directory: {raw}")
    return files


def _cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = build_pipeline(Settings.from_env())
    files = _iter_files(args.paths)
    if not files:
        print("nothing to ingest", file=sys.stderr)
        return 1
    for file_path in files:
        result = pipeline.ingest_file(file_path)
        print(f"indexed {result.source} ({result.chunks} chunks, id={result.document_id})")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    pipeline = build_pipeline(Settings.from_env())
    answer = pipeline.query(args.question, k=args.top_k)
    print(answer.text)
    if args.show_sources:
        print()
        for chunk in answer.chunks:
            print(f"  {chunk.score:.3f}  {chunk.source}#{chunk.chunk_index}")
    return 0


def _cmd_stats(_: argparse.Namespace) -> int:
    pipeline = build_pipeline(Settings.from_env())
    stats = pipeline.store.stats()
    print(f"documents: {stats['documents']}")
    print(f"chunks:    {stats['chunks']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "the API server requires the 'api' extra: pip install 'ragserve[api]'",
            file=sys.stderr,
        )
        return 1
    uvicorn.run(
        "ragserve.api:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragserve",
        description="Retrieval-augmented QA over your documents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index text files or directories.")
    ingest.add_argument("paths", nargs="+", help="Files or directories (.txt, .md, .rst).")
    ingest.set_defaults(func=_cmd_ingest)

    query = subparsers.add_parser("query", help="Ask a question over the indexed documents.")
    query.add_argument("question", help="Natural-language question.")
    query.add_argument("-k", "--top-k", type=int, default=4, help="Chunks to retrieve (default 4).")
    query.add_argument(
        "--show-sources", action="store_true", help="Print retrieved sources and scores."
    )
    query.set_defaults(func=_cmd_query)

    stats = subparsers.add_parser("stats", help="Show index statistics.")
    stats.set_defaults(func=_cmd_stats)

    serve = subparsers.add_parser("serve", help="Run the HTTP API.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes.")
    serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
