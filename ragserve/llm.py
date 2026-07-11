"""Answer generation backends.

* :class:`ExtractiveAnswerer` - returns the most relevant retrieved
  passages verbatim, tagged with their sources. No dependencies, no
  network. Useful for development, tests, and environments without an
  LLM provider.
* :class:`OpenAIAnswerer` - sends the retrieved context to a chat
  completion endpoint and returns a generated answer. Requires the
  ``openai`` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .pipeline import RetrievedChunk

_SYSTEM_PROMPT = (
    "You are a careful assistant. Answer the question using only the"
    " provided context. Cite sources by their bracketed numbers. If the"
    " context does not contain the answer, say that you do not know."
)


class Answerer(Protocol):
    """Anything that can produce an answer from retrieved chunks."""

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str: ...


class ExtractiveAnswerer:
    """Returns top passages verbatim instead of generating text."""

    def __init__(self, max_passages: int = 2, min_score: float = 0.05) -> None:
        self.max_passages = max_passages
        self.min_score = min_score

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        relevant = [c for c in chunks if c.score >= self.min_score]
        if not relevant:
            return "No relevant passages were found in the indexed documents."
        parts = [f"[{c.source}] {c.text}" for c in relevant[: self.max_passages]]
        return "\n\n".join(parts)


class OpenAIAnswerer:
    """Generates answers with the OpenAI chat API or a compatible endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.2,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    @staticmethod
    def _build_context(chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[{i + 1}] (source: {chunk.source})\n{chunk.text}"
            for i, chunk in enumerate(chunks)
        )

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        import httpx

        if not chunks:
            return "No relevant passages were found in the indexed documents."
        user_prompt = (
            f"Context:\n{self._build_context(chunks)}\n\nQuestion: {question}"
        )
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
