"""Time-based fallback for stage transitions — the key differentiator.

A per-stage max-duration timer (an asyncio background task) starts when a stage
begins. If the normal switching logic (the LLM calling the stage's handoff tool)
has not fired within the limit, the timer force-triggers the *same* handoff path
the tool would, guaranteeing the interview always progresses — even if the model
never calls the tool.

Double-firing is prevented one level up by `InterviewData.transition_lock`: both
the tool and this timer go through the same guarded handoff helper, which cancels
the timer the moment a transition starts.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from common.logging import get_logger

log = get_logger(__name__)


class StageFallback:
    """Fire `on_timeout` once, `delay_seconds` after `start()`, unless cancelled."""

    def __init__(
        self,
        delay_seconds: float,
        on_timeout: Callable[[], Awaitable[None]],
        *,
        stage: str,
    ) -> None:
        self._delay = delay_seconds
        self._on_timeout = on_timeout
        self._stage = stage
        self._task: asyncio.Task[None] | None = None

    def start(self) -> StageFallback:
        self._task = asyncio.create_task(self._run())
        return self

    async def _run(self) -> None:
        try:
            await asyncio.sleep(self._delay)
        except asyncio.CancelledError:
            return  # a real handoff happened first; nothing to do
        log.info("fallback_timer_fired", stage=self._stage, after_seconds=self._delay)
        await self._on_timeout()

    def cancel(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
