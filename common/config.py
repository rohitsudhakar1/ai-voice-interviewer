"""Central configuration, loaded from environment / .env via pydantic-settings.

All secrets live in .env (gitignored); .env.example documents every key.
Model names and the fallback timer are config values, never hardcoded at the
call site, so providers and timings are swappable without code edits.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── LLM (shared) ────────────────────────────────────────────────
    llm_provider: str = "openai"
    llm_classify_model: str = "gpt-4o-mini"  # cheap path: link classification
    llm_reason_model: str = "gpt-4o"  # strong path: careers/role reasoning
    openai_api_key: str | None = None

    # ── Job Source Agent ────────────────────────────────────────────
    linkedin_provider: str = "fixture"  # "fixture" | "api"
    linkedin_api_key: str | None = None

    # ── Voice Interviewer (LiveKit) ─────────────────────────────────
    livekit_url: str | None = None
    livekit_api_key: str | None = None
    livekit_api_secret: str | None = None
    deepgram_api_key: str | None = None
    cartesia_api_key: str | None = None
    # Conversational LLM driving the interview (cascaded STT->LLM->TTS).
    interview_llm_model: str = "gpt-4o-mini"
    # Per-stage max duration before the fallback timer force-advances the
    # interview stage. Short default makes the fallback easy to observe;
    # raise it (minutes) for realistic interviews.
    interview_fallback_seconds: float = 45.0


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
