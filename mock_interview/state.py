"""Shared interview state, persisted across stages by the AgentSession.

A single `InterviewData` instance is owned by the session (`AgentSession[InterviewData]`)
and is reachable from every agent and tool via `context.userdata` / `session.userdata`,
so it carries the candidate's details and the stage machinery across the handoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid a runtime import cycle (fallback imports nothing from here)
    from mock_interview.fallback import StageFallback


@dataclass
class InterviewData:
    # ── Config-driven ───────────────────────────────────────────────
    fallback_seconds: float = 45.0  # per-stage max duration before forced advance

    # ── Collected during the interview ──────────────────────────────
    candidate_name: str | None = None
    intro_summary: str | None = None
    experience_notes: str | None = None

    # ── Stage machinery ─────────────────────────────────────────────
    current_stage: str = "intro"  # "intro" | "experience" | "done"
    stage_start_time: float = 0.0
    # Guards a single stage transition so the function tool and the fallback
    # timer can never both fire it. Reset to False when each new stage begins.
    transition_lock: bool = False
    # The active stage's fallback timer, so a real handoff can cancel it.
    fallback: StageFallback | None = None
