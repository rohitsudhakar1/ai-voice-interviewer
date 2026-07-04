"""Thin, provider-swappable LLM client.

One small surface so the provider is a config value, never hardcoded at the
call site. Two intents:
  * classify() -> cheap model, for link/text classification.
  * reason()   -> strong model, for the careers/role pick fallback.

OpenAI is the default provider. Adding another provider means
adding one class that implements `LLMClient` and a branch in `get_llm()`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from common.config import Settings, get_settings


@runtime_checkable
class LLMClient(Protocol):
    """Minimal chat surface. Implement this to swap providers."""

    def chat(self, prompt: str, *, model: str, temperature: float = 0.0) -> str: ...


class OpenAIClient:
    """OpenAI Chat Completions adapter. `openai` is imported lazily so the
    package is only required when the LLM fallback path is actually used."""

    def __init__(self, api_key: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)

    def chat(self, prompt: str, *, model: str, temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return (resp.choices[0].message.content or "").strip()


class LLM:
    """Front door used by the rest of the code: picks model by intent."""

    def __init__(self, client: LLMClient, settings: Settings) -> None:
        self._client = client
        self._classify_model = settings.llm_classify_model
        self._reason_model = settings.llm_reason_model

    def classify(self, prompt: str) -> str:
        return self._client.chat(prompt, model=self._classify_model)

    def reason(self, prompt: str) -> str:
        return self._client.chat(prompt, model=self._reason_model)


def get_llm(settings: Settings | None = None) -> LLM:
    """Build the configured LLM. Raises if the chosen provider lacks a key —
    callers on the heuristic-first path never reach here unless they fall back."""
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()

    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "LLM fallback needed but OPENAI_API_KEY is not set. "
                "The heuristic path requires no key; set the key to enable fallback."
            )
        client: LLMClient = OpenAIClient(settings.openai_api_key)
    else:
        raise RuntimeError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")

    return LLM(client, settings)
