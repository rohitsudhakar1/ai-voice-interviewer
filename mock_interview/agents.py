"""The two interview stages and the switching logic between them.

Stages:
  * IntroAgent       — the self-introduction stage.
  * ExperienceAgent  — the past-experience stage.

Both normal (LLM-driven) and fallback (timer-driven) transitions go through the
SAME guarded helpers (`_begin_experience_handoff`, `_conclude_interview`). The
`transition_lock` in `InterviewData` makes the two mutually exclusive, so a stage
is never entered twice and prompts are never repeated.

On handoff we pass `chat_ctx.copy(exclude_instructions=True)`: the next agent
inherits the conversation history but uses its OWN persona/instructions, so it
won't re-introduce itself or re-ask what's already been answered.
"""

from __future__ import annotations

import time

from livekit.agents import Agent, AgentSession, ChatContext, RunContext, function_tool

from common.logging import get_logger
from mock_interview.fallback import StageFallback
from mock_interview.state import InterviewData

log = get_logger(__name__)

# Shared persona prefix; each stage appends its own goal so the two never conflict.
_INTERVIEWER = (
    "You are Sam, a warm, concise technical interviewer conducting a short mock "
    "interview. Keep your turns brief and conversational, ask one question at a "
    "time, and never read lists or headers aloud."
)


# ── Guarded transitions (shared by the tool and the fallback timer) ──────────

def _begin_experience_handoff(
    session: AgentSession[InterviewData], *, trigger: str
) -> ExperienceAgent | None:
    """Build the ExperienceAgent for the intro -> experience handoff, exactly
    once. Returns None if a transition is already underway (lock held)."""
    data = session.userdata
    if data.transition_lock:
        log.info("handoff_skipped", to="experience", reason="lock_held", trigger=trigger)
        return None
    data.transition_lock = True
    if data.fallback is not None:
        data.fallback.cancel()  # stop the timer the instant a real handoff starts
    log.info("handoff", **{"from": "intro", "to": "experience", "trigger": trigger})
    # Inherit history, drop the prior persona so the new stage owns its prompt.
    inherited = session.current_agent.chat_ctx.copy(exclude_instructions=True)
    return ExperienceAgent(chat_ctx=inherited)


async def _conclude_interview(session: AgentSession[InterviewData], *, trigger: str) -> None:
    """End the interview after the experience stage, exactly once."""
    data = session.userdata
    if data.transition_lock:
        log.info("conclude_skipped", reason="lock_held", trigger=trigger)
        return
    data.transition_lock = True
    if data.fallback is not None:
        data.fallback.cancel()
    data.current_stage = "done"
    log.info("handoff", **{"from": "experience", "to": "done", "trigger": trigger})
    session.generate_reply(
        instructions=(
            "The interview is now complete. Warmly thank the candidate (use their "
            "name if you know it), give a brief one-sentence positive closing, and "
            "say goodbye. Do not ask any further questions."
        )
    )


# ── Stage 1: self-introduction ───────────────────────────────────────────────

class IntroAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                f"{_INTERVIEWER} You are in the SELF-INTRODUCTION stage. Greet the "
                "candidate once, then ask them to introduce themselves — their name "
                "and a brief background. A short follow-up is fine. As soon as you "
                "have their name and a brief self-introduction, call the "
                "`intro_complete` tool. Do not dig into past work experience yet."
            )
        )

    async def on_enter(self) -> None:
        data: InterviewData = self.session.userdata
        data.current_stage = "intro"
        data.transition_lock = False
        data.stage_start_time = time.monotonic()
        data.fallback = StageFallback(
            data.fallback_seconds, self._on_fallback, stage="intro"
        ).start()
        log.info("stage_enter", stage="intro", fallback_seconds=data.fallback_seconds)
        self.session.generate_reply(
            instructions=(
                "Greet the candidate warmly as their interviewer, then ask them to "
                "introduce themselves."
            )
        )

    async def _on_fallback(self) -> None:
        """Timer-driven path: force the same handoff the tool would have made."""
        next_agent = _begin_experience_handoff(self.session, trigger="fallback_timer")
        if next_agent is not None:
            self.session.update_agent(next_agent)

    @function_tool
    async def intro_complete(
        self,
        context: RunContext[InterviewData],
        candidate_name: str,
        intro_summary: str,
    ) -> ExperienceAgent | None:
        """Record the candidate's self-introduction and advance to the experience stage.

        Call this once you know the candidate's name and have a one-sentence summary
        of their self-introduction.

        Args:
            candidate_name: The candidate's name.
            intro_summary: One sentence summarizing their self-introduction.
        """
        data = context.userdata
        data.candidate_name = candidate_name
        data.intro_summary = intro_summary
        # Normal (LLM-driven) path: returning the Agent performs the handoff.
        return _begin_experience_handoff(context.session, trigger="tool")


# ── Stage 2: past experience ─────────────────────────────────────────────────

class ExperienceAgent(Agent):
    def __init__(self, chat_ctx: ChatContext | None = None) -> None:
        super().__init__(
            instructions=(
                f"{_INTERVIEWER} You are in the PAST-EXPERIENCE stage. The candidate "
                "has ALREADY introduced themselves, so do NOT greet them again, "
                "re-introduce yourself, or ask their name. Ask about one significant "
                "or relevant past work experience, with brief follow-ups. Once you "
                "have a solid sense of that experience, call the `experience_complete` tool."
            ),
            chat_ctx=chat_ctx,
        )

    async def on_enter(self) -> None:
        data: InterviewData = self.session.userdata
        data.current_stage = "experience"
        data.transition_lock = False  # fresh stage -> allow its own single transition
        data.stage_start_time = time.monotonic()
        data.fallback = StageFallback(
            data.fallback_seconds, self._on_fallback, stage="experience"
        ).start()
        log.info("stage_enter", stage="experience", fallback_seconds=data.fallback_seconds)
        self.session.generate_reply(
            instructions=(
                "In one short sentence, naturally transition into talking about their "
                "experience, then ask about one significant or relevant past work "
                "experience. Do not greet, re-introduce yourself, or re-ask anything "
                "already answered."
            )
        )

    async def _on_fallback(self) -> None:
        """Timer-driven path: conclude the interview if the tool never fired."""
        await _conclude_interview(self.session, trigger="fallback_timer")

    @function_tool
    async def experience_complete(
        self,
        context: RunContext[InterviewData],
        experience_notes: str,
    ) -> None:
        """Record notes on the candidate's key past experience and conclude the interview.

        Call this once the candidate has described one significant experience in
        enough detail.

        Args:
            experience_notes: One or two sentences capturing the key experience.
        """
        context.userdata.experience_notes = experience_notes
        await _conclude_interview(context.session, trigger="tool")
