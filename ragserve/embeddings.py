"""Embedding backends.

Two implementations are provided:

* :class:`HashEmbedder` - a deterministic, dependency-free feature-hashing
  embedder. Good for local development, tests, and air-gapped deployments.
* :class:`OpenAIEmbedder` - calls the OpenAI embeddings API (or any
  compatible endpoint) over HTTP. Requires the ``openai`` extra.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A small stopword list keeps high-frequency function words from
# dominating the similarity signal.
_STOPWORDS = frozenset(
    """
    a about after all also an and any are as at be because been before but by
    can could did do does for from had has have how i if in into is it its
    just like more most much my no not of on one only or other our out over
    should so some such than that the their them then there these they this
    to too under up use very was we were what when where which while who why
    will with would you your
    """.split()
)


class Embedder(Protocol):
    """Anything that can turn text into a fixed-size vector."""

    dim: int

    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]: ...


def _tokenize(text: str) -> list[str]:
    words = [w for w in _TOKEN_RE.findall(text.lower()) if w not in _STOPWORDS]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
    return words + bigrams


class HashEmbedder:
    """Signed feature hashing over unigrams and bigrams.

    Deterministic and dependency-free. Vectors are L2-normalized, so the
    dot product of two embeddings equals their cosine similarity.
    """

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class OpenAIEmbedder:
    """Embeddings via the OpenAI API or any compatible endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = dim
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        response = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": list(texts)},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        ordered = sorted(payload["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in ordered]
