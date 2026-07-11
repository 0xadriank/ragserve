from __future__ import annotations

import pytest

from ragserve import cli
from tests.conftest import COFFEE_DOC


@pytest.fixture()
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGSERVE_DB_PATH", str(tmp_path / "cli-index.db"))
    return tmp_path


def test_iter_files_walks_directories(tmp_path):
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "notes.py").write_text("x = 1", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.rst").write_text("c", encoding="utf-8")

    names = [f.name for f in cli._iter_files([str(tmp_path)])]
    assert names == ["a.txt", "b.md", "c.rst"]


def test_iter_files_accepts_explicit_files(tmp_path):
    file_path = tmp_path / "raw.log"
    file_path.write_text("hello", encoding="utf-8")
    assert cli._iter_files([str(file_path)]) == [file_path]


def test_iter_files_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli._iter_files([str(tmp_path / "missing.md")])


def test_ingest_query_stats_roundtrip(cli_env, capsys):
    docs = cli_env / "docs"
    docs.mkdir()
    (docs / "coffee.md").write_text(COFFEE_DOC, encoding="utf-8")

    assert cli.main(["ingest", str(docs)]) == 0
    out = capsys.readouterr().out
    assert "indexed coffee.md" in out

    question = "What water temperature for pour over?"
    assert cli.main(["query", question, "--show-sources"]) == 0
    out = capsys.readouterr().out
    assert "92" in out
    assert "coffee.md#" in out

    assert cli.main(["stats"]) == 0
    out = capsys.readouterr().out
    assert "documents: 1" in out


def test_ingest_with_no_matching_files_fails(cli_env, capsys):
    empty = cli_env / "empty"
    empty.mkdir()
    assert cli.main(["ingest", str(empty)]) == 1
    assert "nothing to ingest" in capsys.readouterr().err


def test_serve_passes_options_to_uvicorn(monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    calls = {}

    def fake_run(app, **kwargs):
        calls["app"] = app
        calls.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert cli.main(["serve", "--host", "0.0.0.0", "--port", "9001", "--reload"]) == 0
    assert calls["app"] == "ragserve.api:create_app"
    assert calls["factory"] is True
    assert calls["host"] == "0.0.0.0"
    assert calls["port"] == 9001
    assert calls["reload"] is True
