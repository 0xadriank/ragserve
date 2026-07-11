from __future__ import annotations

import pytest

from ragserve.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_a_single_chunk():
    chunks = chunk_text("Hello world.", chunk_size=100, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."
    assert chunks[0].index == 0


def test_paragraphs_are_packed_up_to_chunk_size():
    text = "\n\n".join(["alpha " * 10, "beta " * 10, "gamma " * 10])
    chunks = chunk_text(text, chunk_size=1000, overlap=100)
    assert len(chunks) == 1
    assert "alpha" in chunks[0].text
    assert "gamma" in chunks[0].text


def test_long_paragraph_is_split_on_word_boundaries():
    words = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(words, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    for chunk in chunks:
        assert not chunk.text.startswith(" ")
        assert not chunk.text.endswith(" ")
        # Words are never cut in half.
        for token in chunk.text.split():
            assert token.startswith("word")


def test_chunk_indices_are_sequential():
    words = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(words, chunk_size=200, overlap=40)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap():
    words = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(words, chunk_size=200, overlap=60)
    for first, second in zip(chunks, chunks[1:], strict=False):
        first_words = set(first.text.split())
        second_words = set(second.text.split())
        assert first_words & second_words


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_parameters_raise(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=chunk_size, overlap=overlap)
