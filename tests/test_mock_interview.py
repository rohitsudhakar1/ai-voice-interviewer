"""Tests for the interview stage machine — the core guarantees:

  * the function tool and the fallback timer can NEVER both fire a transition;
  * the fallback timer force-advances when the tool never fires;
  * handoff inherits history but drops the prior persona
    (chat_ctx.copy(exclude_instructions=True)).

These run offline with a fake session — no LiveKit server, no API keys.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from livekit.agents import ChatContext

from mock_interview.agents import (
    ExperienceAgent,
    IntroAgent,
    _begin_experience_handoff,
    _conclude_interview,
)
from mock_interview.fallback import StageFallback
from mock_interview.state import InterviewData


class _SpyTimer:
    """Stands in for an active StageFallback so we can assert it gets cancelled."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class _RecordingChatCtx:
    """Captures the kwargs passed to .copy() and returns a real empty context."""

    def __init__(self) -> None:
        self.copy_calls: list[dict[str, object]] = []

    def copy(self, **kwargs: object) -> ChatContext:
        self.copy_calls.append(kwargs)
        return ChatContext.empty()


class FakeSession:
    """Minimal stand-in for AgentSession used by the transition helpers."""

    def __init__(self, userdata: InterviewData, current_agent: object) -> None:
        self.userdata = userdata
        self.current_agent = current_agent
        self.updated_to: list[object] = []
        self.replies: list[object] = []

    def update_agent(self, agent: object) -> None:
        self.updated_to.append(agent)
        self.current_agent = agent

    def generate_reply(self, *, instructions: object = None) -> None:
        self.replies.append(instructions)


def _intro_session() -> FakeSession:
    data = InterviewData(fallback_seconds=45.0)
    data.fallback = _SpyTimer()  # type: ignore[assignment]
    return FakeSession(data, current_agent=SimpleNamespace(chat_ctx=_RecordingChatCtx()))


# ── No double transition: tool first, then timer ────────────────────────────


def test_tool_then_timer_does_not_double_transition() -> None:
    session = _intro_session()

    # Normal path (tool) fires first.
    tool_agent = _begin_experience_handoff(session, trigger="tool")  # type: ignore[arg-type]
    assert isinstance(tool_agent, ExperienceAgent)
    assert session.userdata.transition_lock is True
    assert session.userdata.fallback.cancelled is True  # type: ignore[union-attr]

    # Timer fires afterwards -> blocked by the lock, no second agent.
    timer_agent = _begin_experience_handoff(session, trigger="fallback_timer")  # type: ignore[arg-type]
    assert timer_agent is None


# ── No double transition: timer first, then tool ────────────────────────────


def test_timer_then_tool_does_not_double_transition() -> None:
    session = _intro_session()

    timer_agent = _begin_experience_handoff(session, trigger="fallback_timer")  # type: ignore[arg-type]
    assert isinstance(timer_agent, ExperienceAgent)
    assert session.userdata.transition_lock is True

    tool_agent = _begin_experience_handoff(session, trigger="tool")  # type: ignore[arg-type]
    assert tool_agent is None


def test_handoff_copies_history_excluding_instructions() -> None:
    session = _intro_session()
    _begin_experience_handoff(session, trigger="tool")  # type: ignore[arg-type]
    recorder = session.current_agent.chat_ctx  # the SimpleNamespace recorder
    # The lock flipped current_agent? No — helper builds but doesn't switch here.
    # current_agent is still the recorder; assert copy() was called correctly.
    assert recorder.copy_calls == [{"exclude_instructions": True}]


# ── Conclude (experience -> done) is also single-fire ───────────────────────


async def test_conclude_interview_fires_once() -> None:
    data = InterviewData()
    data.current_stage = "experience"
    data.fallback = _SpyTimer()  # type: ignore[assignment]
    session = FakeSession(data, current_agent=SimpleNamespace())

    await _conclude_interview(session, trigger="tool")  # type: ignore[arg-type]
    assert data.current_stage == "done"
    assert data.transition_lock is True
    assert len(session.replies) == 1  # the closing reply
    assert data.fallback.cancelled is True  # type: ignore[union-attr]

    # A late timer must not produce a second closing.
    await _conclude_interview(session, trigger="fallback_timer")  # type: ignore[arg-type]
    assert len(session.replies) == 1


# ── The timer actually fires (and cancel stops it) ──────────────────────────


async def test_stage_fallback_fires_after_delay() -> None:
    fired = asyncio.Event()

    async def on_timeout() -> None:
        fired.set()

    StageFallback(0.02, on_timeout, stage="intro").start()
    await asyncio.wait_for(fired.wait(), timeout=1.0)
    assert fired.is_set()


async def test_stage_fallback_cancel_prevents_fire() -> None:
    calls = 0

    async def on_timeout() -> None:
        nonlocal calls
        calls += 1

    timer = StageFallback(0.05, on_timeout, stage="intro").start()
    timer.cancel()
    await asyncio.sleep(0.1)
    assert calls == 0


# ── The two stage agents carry distinct, non-conflicting personas ───────────


def test_stage_personas_are_distinct() -> None:
    intro = IntroAgent()
    exp = ExperienceAgent(chat_ctx=ChatContext.empty())
    assert "SELF-INTRODUCTION" in intro.instructions
    assert "PAST-EXPERIENCE" in exp.instructions
    # The experience stage must explicitly avoid re-greeting / re-asking.
    assert "not greet" in exp.instructions.lower() or "do not greet" in exp.instructions.lower()


def test_stages_each_expose_one_tight_tool() -> None:
    # Tight tool surface: each stage exposes exactly its one handoff tool.
    assert [t.info.name for t in IntroAgent().tools] == ["intro_complete"]
    assert [t.info.name for t in ExperienceAgent(chat_ctx=ChatContext.empty()).tools] == [
        "experience_complete"
    ]
